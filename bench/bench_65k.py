#!/usr/bin/env python3
"""Clean prefill + concurrent decode benchmark at 65k context (zero external deps).

Measures for each concurrency C in --concurrencies:
  1. PREFILL (0% prefix-cache hit): C unique prompts of ~ctx tokens, max_tokens=16.
     Reports aggregate prefill tok/s = sum(prompt_tokens) / wall_prefill_s
     and per-request prefill tok/s.
  2. CONCURRENT DECODE at ctx: re-issues the exact C unique prompts with
     max_tokens=256 (prefix-cache warm -> all C streams enter decode together
     within ~0.5s and decode simultaneously at full 65k context for all 256 tokens!).
     Reports per-request decode tok/s, aggregate sum tok/s, true overlap-window
     decode tok/s (when all C streams are active simultaneously), and MTP
     acceptance metrics from /metrics.
"""

import argparse
import concurrent.futures
import http.client
import json
import re
import statistics
import time
import urllib.parse
import urllib.request


def get_metrics(base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    with urllib.request.urlopen(f"{base_url}/metrics", timeout=10) as r:
        for line in r.read().decode("utf-8", errors="replace").splitlines():
            if line.startswith("#") or not line.strip():
                continue
            m = re.match(r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([0-9eE.+-]+)$", line)
            if m:
                key, val = m.group(1), float(m.group(2))
                out[key] = out.get(key, 0.0) + val
    return out


def tokenize_len(base_url: str, model: str, text: str) -> int:
    req = urllib.request.Request(
        f"{base_url}/tokenize",
        data=json.dumps({"model": model, "prompt": text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return int(json.loads(r.read().decode())["count"])


def build_prompt(base_url: str, model: str, target_tokens: int, salt: str) -> tuple[str, int]:
    header = (
        f"Benchmark session {salt}. You are analyzing an engineering log archive.\n"
        f"Each paragraph below has a unique record ID and technical summary.\n\n"
    )
    footer = (
        f"\n\nEnd of archive ({salt}). Based on the archive above, write a detailed "
        f"multi-paragraph technical analysis of distributed GPU inference scheduling, "
        f"memory bandwidth bottlenecks, and speculative decoding efficiency."
    )
    if target_tokens <= 256:
        prompt = header + footer
        return prompt, tokenize_len(base_url, model, prompt)

    vocab_sentences = [
        "PCIe Gen4 x16 peer-to-peer DMA transfers sustain approximately 25 GB/s unidirectional bandwidth per card across switched root complexes.",
        "Pipeline parallelism partitions layers evenly across stages while micro-batch spreading keeps both stage groups concurrently active.",
        "Mixture-of-Experts routing activates a sparse subset of quantized experts per token, making decode strongly memory-bandwidth bound.",
        "Gated Delta Product linear attention maintains fixed-size recurrent state per head regardless of total prompt sequence length.",
        "Sparse multi-query attention selects the top-2048 key-value pages using an FP8 lightning indexer before full BF16 attention.",
        "Multi-token prediction speculatively proposes draft continuations verified in a single forward pass to amortize weight loads.",
        "CUDA graph capture eliminates host Python dispatch overhead across small decode batches while piecewise graphs handle dynamic attention.",
        "Adaptive LRU scheduling rotates active decode streams across pipeline stages to avoid serializing micro-batches on one rank group.",
    ]
    sample_lines = [
        f"[REC-{salt}-{i:05d}] shard={(i*7)%13} node={(i*3)%8} lat={(i*17)%991}us: {vocab_sentences[i % len(vocab_sentences)]}"
        for i in range(40)
    ]
    block_toks = tokenize_len(base_url, model, "\n".join(sample_lines) + "\n")
    base_toks = tokenize_len(base_url, model, header + footer)
    need_toks = max(0, target_tokens - base_toks)
    n_lines = max(1, int(round(need_toks / (block_toks / len(sample_lines)))))

    def make_body(count: int) -> str:
        shift = sum(ord(c) for c in salt)
        return "\n".join(
            f"[REC-{salt}-{i:05d}] shard={(i*7+3)%13} node={(i*5+1)%8} lat={(i*29+11)%997}us: "
            f"{vocab_sentences[(i + shift) % len(vocab_sentences)]}"
            for i in range(count)
        ) + "\n"

    prompt = header + make_body(n_lines) + footer
    actual = tokenize_len(base_url, model, prompt)
    if abs(actual - target_tokens) > max(128, int(target_tokens * 0.02)):
        ratio = (target_tokens - base_toks) / max(1, actual - base_toks)
        n_lines = max(1, int(round(n_lines * ratio)))
        prompt = header + make_body(n_lines) + footer
        actual = tokenize_len(base_url, model, prompt)
    return prompt, actual


def run_one(base_url: str, model: str, prompt: str, max_tokens: int, req_idx: int) -> dict:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")

    conn = http.client.HTTPConnection(host, port, timeout=1800)
    t_start = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err[:500]}")

    t_first = None
    chunks = 0
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    usage = None

    while True:
        raw_line = resp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        obj = json.loads(data_str)
        if obj.get("usage"):
            usage = obj["usage"]
        choices = obj.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
            c_txt = delta.get("content") or ""
            if r_txt or c_txt:
                if t_first is None:
                    t_first = time.perf_counter()
                chunks += 1
                if r_txt:
                    reasoning_parts.append(r_txt)
                if c_txt:
                    content_parts.append(c_txt)

    t_end = time.perf_counter()
    conn.close()

    ttft = (t_first - t_start) if t_first is not None else (t_end - t_start)
    decode_s = (t_end - t_first) if t_first is not None else 0.0
    prompt_toks = (usage or {}).get("prompt_tokens", 0)
    comp_toks = (usage or {}).get("completion_tokens", chunks)
    cached_toks = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return {
        "req_idx": req_idx,
        "t_start": t_start,
        "t_first": t_first or t_end,
        "t_end": t_end,
        "ttft_s": ttft,
        "decode_s": decode_s,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "prefill_tps": prompt_toks / ttft if ttft > 0 else 0.0,
        "decode_tps": max(comp_toks - 1, 0) / decode_s if decode_s > 0 else 0.0,
        "preview": ("".join(reasoning_parts) + " || " + "".join(content_parts))[:150].replace("\n", " "),
    }


def run_batch(base_url: str, model: str, prompts: list[str], max_tokens: int) -> tuple[list[dict], dict]:
    c = len(prompts)
    m_before = get_metrics(base_url)
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
        futs = [pool.submit(run_one, base_url, model, prompts[i], max_tokens, i) for i in range(c)]
        results = [f.result() for f in futs]
    m_after = get_metrics(base_url)
    drafts = m_after.get("vllm:spec_decode_num_draft_tokens_total", 0.0) - m_before.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
    accepted = m_after.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) - m_before.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
    steps = m_after.get("vllm:spec_decode_num_drafts_total", 0.0) - m_before.get("vllm:spec_decode_num_drafts_total", 0.0)
    spec = {
        "accept_rate": round(accepted / drafts, 3) if drafts > 0 else 0.0,
        "mean_tok_per_step": round(1.0 + accepted / steps, 2) if steps > 0 else 0.0,
    }
    return results, spec


def bench_concurrency(base_url: str, model: str, c: int, ctx: int, max_tokens: int, label: str) -> dict:
    run_id = f"{label}-c{c}-{int(time.time()*1000)%1000000}"
    prompts = [build_prompt(base_url, model, ctx, f"{run_id}-r{i}")[0] for i in range(c)]

    # Phase 1: Pure cold prefill (0% cache hit, max_tokens=16)
    res_p, _ = run_batch(base_url, model, prompts, 16)
    t_launch = min(r["t_start"] for r in res_p)
    t_last_ttft = max(r["t_first"] for r in res_p)
    tot_prompt = sum(r["prompt_tokens"] for r in res_p)
    tot_cached_p = sum(r["cached_tokens"] for r in res_p)
    prefill_wall = max(t_last_ttft - t_launch, 1e-6)
    prefill_agg_tps = round(tot_prompt / prefill_wall, 1)
    prefill_per_req_tps = round(statistics.mean(r["prefill_tps"] for r in res_p), 1)

    # Phase 2: Pure concurrent decode at full 65k context (reuse exact prompts -> all C enter decode together!)
    res_d, spec_d = run_batch(base_url, model, prompts, max_tokens)
    t_first_d = min(r["t_first"] for r in res_d)
    t_last_d = max(r["t_end"] for r in res_d)
    tot_comp = sum(r["completion_tokens"] for r in res_d)
    tot_cached_d = sum(r["cached_tokens"] for r in res_d)
    dec_per_req = [r["decode_tps"] for r in res_d]
    dec_wall = max(t_last_d - t_first_d, 1e-6)

    out = {
        "label": label,
        "concurrency": c,
        "ctx": ctx,
        "prompt_tokens_each": [r["prompt_tokens"] for r in res_p],
        "prefill_cached_tokens": tot_cached_p,
        "prefill_ttft_s_each": [round(r["ttft_s"], 3) for r in res_p],
        "prefill_wall_s": round(prefill_wall, 3),
        "prefill_agg_tps": prefill_agg_tps,
        "prefill_per_req_mean_tps": prefill_per_req_tps,
        "decode_cached_tokens": tot_cached_d,
        "decode_ttft_s_each": [round(r["ttft_s"], 3) for r in res_d],
        "decode_s_each": [round(r["decode_s"], 3) for r in res_d],
        "decode_per_req_mean_tps": round(statistics.mean(dec_per_req), 2),
        "decode_agg_sum_tps": round(sum(dec_per_req), 2),
        "decode_agg_wall_tps": round(max(tot_comp - c, 0) / dec_wall, 2),
        "mtp_accept_rate": spec_d["accept_rate"],
        "mtp_mean_tok_per_step": spec_d["mean_tok_per_step"],
        "preview": res_d[0]["preview"],
    }
    print(f"\n=== [{label}] C={c} @ {ctx} ctx ===", flush=True)
    print(f"  PREFILL (cold, cached={tot_cached_p}): TTFT={out['prefill_ttft_s_each']}s -> agg={out['prefill_agg_tps']} tok/s | per-req={out['prefill_per_req_mean_tps']} tok/s", flush=True)
    print(f"  DECODE  (warm, cached={tot_cached_d}): TTFT={out['decode_ttft_s_each']}s dec={out['decode_s_each']}s -> per-req={out['decode_per_req_mean_tps']} tok/s | agg(sum)={out['decode_agg_sum_tps']} tok/s | agg(wall)={out['decode_agg_wall_tps']} tok/s", flush=True)
    print(f"  MTP     : accept={out['mtp_accept_rate']*100:.1f}% | mean_tok/step={out['mtp_mean_tok_per_step']}", flush=True)
    print(f"  preview : {out['preview']}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--model", default="nemochonk-flash")
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--concurrencies", default="1,4")
    ap.add_argument("--label", default="run")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    results = [
        bench_concurrency(args.url, args.model, int(c), args.ctx, args.max_tokens, args.label)
        for c in args.concurrencies.split(",")
    ]
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
