#!/usr/bin/env python3
"""Capture and analyze a bounded PyTorch GPU trace of nemochonk-flash (PP0 vs PP1 + kernel buckets).

Supports both decode profiling (short or 65k context, C=1..16) and long-context
prefill profiling (--mode prefill --ctx 131072). Zero external Python dependencies.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import glob
import gzip
import http.client
import json
import os
import re
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

from bench_65k import build_prompt

GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}
RANK_PP_TP_RE = re.compile(r"pp(\d+)_tp(\d+)", re.IGNORECASE)


def _parse_base(base_url: str) -> tuple[str, int, str]:
    p = urllib.parse.urlparse(base_url)
    return p.hostname or "127.0.0.1", p.port or 80, p.path.rstrip("/")


def _post_json(base_url: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 120.0) -> tuple[int, str]:
    host, port, prefix = _parse_base(base_url)
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        body = json.dumps(payload).encode() if payload is not None else b""
        conn.request("POST", f"{prefix}{path}", body=body, headers=headers)
        r = conn.getresponse()
        return r.status, r.read().decode("utf-8", "replace")
    finally:
        conn.close()


def _stream_req(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    warmup_tokens: int,
    ready_ev: threading.Event,
    done_prof_ev: threading.Event,
) -> dict[str, Any]:
    host, port, prefix = _parse_base(base_url)
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": True,
    }).encode()
    conn = http.client.HTTPConnection(host, port, timeout=600)
    toks = 0
    times: list[float] = []
    t0 = time.perf_counter()
    try:
        conn.request("POST", f"{prefix}/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {resp.read().decode()[:300]}")
        while True:
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            ds = line[5:].strip()
            if ds == "[DONE]":
                break
            obj = json.loads(ds)
            ch = obj.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    toks += 1
                    times.append(time.perf_counter())
                    if toks >= warmup_tokens and not ready_ev.is_set():
                        ready_ev.set()
                    if done_prof_ev.is_set() and toks >= warmup_tokens + 40:
                        break
    finally:
        ready_ev.set()
        conn.close()
    gaps_ms = [(times[i] - times[i - 1]) * 1000 for i in range(1, len(times))]
    gaps_ms.sort()
    med = gaps_ms[len(gaps_ms) // 2] if gaps_ms else 0.0
    return {"tokens": toks, "elapsed_s": time.perf_counter() - t0, "median_gap_ms": round(med, 2)}


def classify_kernel(name: str, cat: str) -> str:
    n = name.lower()
    if cat in ("gpu_memcpy", "gpu_memset"):
        return "gpu_memcpy_memset"
    if "nccl" in n:
        if "sendrecv" in n:
            return "nccl_pp_sendrecv"
        if "broadcast" in n:
            return "nccl_broadcast"
        if "allreduce" in n:
            return "nccl_allreduce"
        if "allgather" in n:
            return "nccl_allgather"
        return "nccl_other"
    if "pcie_ipc" in n or "all_reduce" in n or "allreduce" in n or "cross_device_reduce" in n or "lamport" in n:
        return "pcie_ipc_or_custom_ar"
    if "humming" in n:
        return "humming_mxfp4_moe"
    if "marlin" in n:
        return "marlin_moe"
    if any(k in n for k in ("gated_delta", "recurrent", "chunk_bwd", "chunk_fwd", "conv1d", "causal_conv", "solve_tril", "wy_fast", "l2norm", "fused_gdn", "gdn_", "gdp")):
        return "gdp_linear_attn"
    if any(k in n for k in ("mqa_logits", "indexer", "fp8_quant_and_cache", "pack_seq", "topk", "select_topk", "radix")):
        return "dsa_indexer"
    if any(k in n for k in ("sparse_mqa", "flash_fwd", "fmha", "paged_attention", "attention")):
        return "sparse_mqa_attn"
    if any(k in n for k in ("wide_read", "wide_write", "wide_residual", "rms_norm", "rmsnorm", "layernorm", "layer_norm")):
        return "wide_residual_norm"
    if any(k in n for k in ("clamped_relu", "relu2", "act_and_mul", "silu", "gelu", "moe_align", "moe_sum", "count_and_sort", "routing", "topk_softmax", "grouped_topk")):
        return "moe_act_routing"
    if any(k in n for k in ("gemm", "gemv", "cutlass", "cublas", "splitk", "ll_bf16", "matmul")):
        return "bf16_dense_gemm"
    if any(k in n for k in ("vocab", "embedding", "sample", "argmax", "softmax", "logit")):
        return "lm_head_embed_sample"
    return "other_elementwise"


def merge_intervals(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not iv:
        return []
    iv = sorted(iv)
    out = [iv[0]]
    for s, e in iv[1:]:
        if s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def load_gpu_events(path: str) -> list[dict[str, Any]]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    evs = data.get("traceEvents", data) if isinstance(data, dict) else data
    out = []
    for e in evs:
        if e.get("ph") == "X" and e.get("cat") in GPU_CATS and e.get("dur", 0) > 0:
            out.append(e)
    return out


def analyze_files(paths: list[str]) -> None:
    paths = sorted(paths)
    by_pp: dict[int, tuple[str, list[dict[str, Any]]]] = {}
    for path in paths:
        bn = os.path.basename(path)
        m = RANK_PP_TP_RE.search(bn)
        pp, tp = (int(m.group(1)), int(m.group(2))) if m else (-1, -1)
        evs = load_gpu_events(path)
        if not evs:
            print(f"== {bn} (pp={pp}, tp={tp}): NO GPU EVENTS ==")
            continue
        if tp == 0 and pp in (0, 1):
            by_pp[pp] = (bn, evs)
        if tp != 0:
            continue

        iv = merge_intervals([(e["ts"], e["ts"] + e["dur"]) for e in evs])
        t0, t1 = iv[0][0], iv[-1][1]
        span_ms = (t1 - t0) / 1000.0
        busy_ms = sum(e - s for s, e in iv) / 1000.0

        buckets: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0])
        per_kernel: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0, ""])
        for e in evs:
            dur_ms = e["dur"] / 1000.0
            b = classify_kernel(e["name"], e["cat"])
            buckets[b][0] += dur_ms
            buckets[b][1] += 1
            k = e["name"][:100]
            per_kernel[k][0] += dur_ms
            per_kernel[k][1] += 1
            per_kernel[k][2] = b

        total_k_ms = sum(v[0] for v in buckets.values())
        print(f"\n======================================================================")
        print(f"RANK pp={pp} tp={tp} ({bn})")
        print(f"  span={span_ms:.2f} ms | GPU-busy={busy_ms:.2f} ms ({100*busy_ms/max(span_ms,1e-6):.1f}%) | kernels={len(evs)} | sum_kernel_ms={total_k_ms:.2f} ms")
        print(f"  --- Kernel Buckets (sorted by total GPU ms) ---")
        for b, (ms, cnt) in sorted(buckets.items(), key=lambda x: -x[1][0]):
            pct = 100.0 * ms / max(total_k_ms, 1e-6)
            print(f"    {b:24s} : {ms:7.2f} ms ({pct:5.1f}%) | {int(cnt):5d} calls | {ms*1000/max(cnt,1):7.1f} us/call")
        print(f"  --- Top 20 Kernels ---")
        for k, (ms, cnt, b) in sorted(per_kernel.items(), key=lambda x: -x[1][0])[:20]:
            pct = 100.0 * ms / max(total_k_ms, 1e-6)
            print(f"    {ms:7.2f} ms ({pct:4.1f}%) {int(cnt):5d}x {ms*1000/max(cnt,1):7.1f}us [{b:18s}] {k}")

    if 0 in by_pp and 1 in by_pp:
        _, e0 = by_pp[0]
        _, e1 = by_pp[1]
        # Exclude blocking NCCL recv/broadcast spin-wait to measure REAL compute overlap!
        def real_compute_iv(evs):
            return merge_intervals([
                (e["ts"], e["ts"] + e["dur"])
                for e in evs
                if not ("nccl" in e["name"].lower() and ("sendrecv" in e["name"].lower() or "broadcast" in e["name"].lower()))
            ])
        iv0 = real_compute_iv(e0)
        iv1 = real_compute_iv(e1)
        if iv0 and iv1:
            ws = max(iv0[0][0], iv1[0][0])
            we = min(iv0[-1][1], iv1[-1][1])
            if we > ws:
                def clip(iv):
                    return [(max(s, ws), min(e, we)) for s, e in iv if e > ws and s < we]
                c0, c1 = clip(iv0), clip(iv1)
                b0 = sum(e - s for s, e in c0) / 1000.0
                b1 = sum(e - s for s, e in c1) / 1000.0
                # Intersection
                i = j = 0
                ov = 0.0
                while i < len(c0) and j < len(c1):
                    s = max(c0[i][0], c1[j][0])
                    e = min(c0[i][1], c1[j][1])
                    if e > s:
                        ov += (e - s)
                    if c0[i][1] < c1[j][1]:
                        i += 1
                    else:
                        j += 1
                ov_ms = ov / 1000.0
                w_ms = (we - ws) / 1000.0
                print(f"\n======================================================================")
                print(f"PP0 vs PP1 REAL COMPUTE OVERLAP (excluding blocking NCCL SendRecv/Broadcast):")
                print(f"  shared window : {w_ms:.2f} ms")
                print(f"  PP0 compute   : {b0:.2f} ms ({100*b0/w_ms:.1f}%)")
                print(f"  PP1 compute   : {b1:.2f} ms ({100*b1/w_ms:.1f}%)")
                print(f"  BOTH active   : {ov_ms:.2f} ms ({100*ov_ms/w_ms:.1f}% of window, {100*ov_ms/max(min(b0,b1),1e-6):.1f}% of min(PP0,PP1))")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--model", default="nemochonk-flash")
    ap.add_argument("--profile-dir", default=os.path.expanduser("~/nemochonk-prof"))
    ap.add_argument("--mode", choices=["decode", "prefill"], default="decode")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--warmup-tokens", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--analyze-only", nargs="*")
    args = ap.parse_args()

    if args.analyze_only:
        analyze_files(args.analyze_only)
        return

    os.makedirs(args.profile_dir, exist_ok=True)
    before = set(glob.glob(os.path.join(args.profile_dir, "*.trace.json*")))
    prefix = f"nemochonk_{args.mode}_c{args.concurrency}_ctx{args.ctx}_{time.strftime('%H%M%S')}"

    if args.mode == "decode":
        print(f"[prof] building C={args.concurrency} prompts at ~{args.ctx} ctx...", flush=True)
        prompts = [build_prompt(args.url, args.model, args.ctx, f"{prefix}-r{i}")[0] for i in range(args.concurrency)]
        # Warm prefix cache first so all C streams enter decode simultaneously!
        if args.ctx > 512:
            print(f"[prof] pre-warming prefix cache for C={args.concurrency} x {args.ctx}...", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                evs = [threading.Event() for _ in range(args.concurrency)]
                done_ev = threading.Event()
                done_ev.set()
                futs = [pool.submit(_stream_req, args.url, args.model, p, 8, 1, evs[i], done_ev) for i, p in enumerate(prompts)]
                for f in futs:
                    f.result()

        ready_evs = [threading.Event() for _ in range(args.concurrency)]
        done_prof_ev = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [
                pool.submit(_stream_req, args.url, args.model, prompts[i], args.max_tokens, args.warmup_tokens, ready_evs[i], done_prof_ev)
                for i in range(args.concurrency)
            ]
            for ev in ready_evs:
                ev.wait(timeout=180)
            print(f"[prof] all {args.concurrency} streams decoding -> POST /start_profile (prefix={prefix})", flush=True)
            sc, body = _post_json(args.url, "/start_profile", {"profile_prefix": prefix})
            if sc != 200:
                raise RuntimeError(f"/start_profile failed: {sc} {body}")
            time.sleep(1.5)
            print(f"[prof] POST /stop_profile", flush=True)
            _post_json(args.url, "/stop_profile")
            done_prof_ev.set()
            res = [f.result() for f in futs]
            print(f"[prof] client streams done: {res}", flush=True)
    else:
        print(f"[prof] building 1 cold prompt at ~{args.ctx} ctx for prefill trace...", flush=True)
        prompt, ntoks = build_prompt(args.url, args.model, args.ctx, f"{prefix}-p0")
        print(f"[prof] prompt={ntoks} tok; launching cold prefill and profiling mid-prefill...", flush=True)
        ready_ev = threading.Event()
        done_ev = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(_stream_req, args.url, args.model, prompt, 16, 1, ready_ev, done_ev)
            # Wait ~50% through prefill so we capture steady-state high-context chunked prefill (~80k-120k)
            time.sleep(8.0 if args.ctx >= 100000 else 3.5)
            print(f"[prof] POST /start_profile (prefix={prefix})", flush=True)
            sc, body = _post_json(args.url, "/start_profile", {"profile_prefix": prefix})
            if sc != 200:
                raise RuntimeError(f"/start_profile failed: {sc} {body}")
            time.sleep(4.0)
            print(f"[prof] POST /stop_profile", flush=True)
            _post_json(args.url, "/stop_profile")
            done_ev.set()
            res = fut.result()
            print(f"[prof] prefill done: {res}", flush=True)

    # Wait for all 8 rank traces to flush to disk
    deadline = time.time() + 60
    new_files: list[str] = []
    while time.time() < deadline:
        cur = set(glob.glob(os.path.join(args.profile_dir, "*.trace.json*")))
        new_files = sorted(cur - before)
        if len(new_files) >= 8:
            time.sleep(1.0)
            break
        time.sleep(0.5)
    print(f"[prof] found {len(new_files)} trace file(s) in {args.profile_dir}", flush=True)
    if new_files:
        analyze_files(new_files)


if __name__ == "__main__":
    main()
