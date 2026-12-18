#!/usr/bin/env python3
"""Mixed decode-during-prefill benchmark: measures active decode tok/s while a
cold 65k-token prompt prefills concurrently (0% prefix cache hit).
"""

import argparse
import concurrent.futures
import json
import statistics
import time

from bench_65k import build_prompt, run_one


def run_mixed(url: str, model: str, n_decodes: int, prefill_ctx: int, max_tokens: int, label: str) -> dict:
    run_id = f"{label}-{int(time.time()*1000)%1000000}"
    dec_prompts = [build_prompt(url, model, 256, f"{run_id}-d{i}")[0] for i in range(n_decodes)]
    pref_prompt, pref_toks = build_prompt(url, model, prefill_ctx, f"{run_id}-p0")

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_decodes + 1) as pool:
        dec_futs = [pool.submit(run_one, url, model, dec_prompts[i], max_tokens, i) for i in range(n_decodes)]
        # Wait 1.0s so all decode streams are actively generating before the 65k prefill hits
        time.sleep(1.0)
        pref_fut = pool.submit(run_one, url, model, pref_prompt, 32, 99)
        dec_res = [f.result() for f in dec_futs]
        pref_res = pref_fut.result()

    per_req_dec = [r["decode_tps"] for r in dec_res]
    out = {
        "label": label,
        "n_decodes": n_decodes,
        "prefill_tokens": pref_res["prompt_tokens"],
        "prefill_cached": pref_res["cached_tokens"],
        "prefill_ttft_s": round(pref_res["ttft_s"], 3),
        "prefill_tps": round(pref_res["prefill_tps"], 1),
        "decode_per_req_mean_tps": round(statistics.mean(per_req_dec), 2),
        "decode_per_req_min_tps": round(min(per_req_dec), 2),
        "decode_agg_sum_tps": round(sum(per_req_dec), 2),
        "decode_s_each": [round(r["decode_s"], 2) for r in dec_res],
    }
    print(f"\n=== [MIXED {label}] {n_decodes} live decodes ({max_tokens} tok) + 1 cold {pref_toks} prefill ===", flush=True)
    print(f"  DECODE DURING PREFILL : per-req={out['decode_per_req_mean_tps']} tok/s (min={out['decode_per_req_min_tps']}) | agg={out['decode_agg_sum_tps']} tok/s | dur={out['decode_s_each']}s", flush=True)
    print(f"  BACKGROUND PREFILL    : {out['prefill_tokens']} tok (cached={out['prefill_cached']}) -> TTFT={out['prefill_ttft_s']}s ({out['prefill_tps']} tok/s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--model", default="nemochonk-flash")
    ap.add_argument("--decodes", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--label", default="mixed")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    res = run_mixed(args.url, args.model, args.decodes, args.ctx, args.max_tokens, args.label)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
