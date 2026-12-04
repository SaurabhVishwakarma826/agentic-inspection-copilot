"""Step 0.4: load-test an OpenAI-compatible LLM server at several concurrency levels.

Closed loop: each level keeps exactly N requests in flight until --num-requests are done.
Every request: ~500-token prompt, answer capped at 200 tokens, temperature 0, streamed.

Usage:
  python bench/load_test.py --server vllm --model qwen7b
  python bench/load_test.py --server vllm --model qwen7b --levels 1 --num-requests 20 --same-prompt
"""
import argparse
import asyncio
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from openai import AsyncOpenAI

SERVERS = {
    "vllm": "http://127.0.0.1:8000/v1",
    "ollama": "http://127.0.0.1:11434/v1",
}
SYSTEM = "You are a road maintenance engineer. Answer in plain English."
N_RECORDS = 10     # ~45 tokens each -> ~500-token prompt in total
MAX_TOKENS = 200   # every answer is cut at 200 tokens


def make_prompt(seed: int) -> str:
    """Synthetic inspection records + a request for a long report.
    A different seed gives different records, so requests don't share a long prefix."""
    rng = random.Random(seed)
    records = [
        f"Section NH{rng.choice([16, 44, 48, 65])}-KM{rng.uniform(10, 400):.1f}: "
        f"IRI {rng.uniform(1.5, 7.5):.1f} m/km, potholes {rng.randint(0, 9)}, "
        f"cracking {rng.randint(0, 40)}%, rut depth {rng.randint(2, 25)} mm, "
        f"last repaired {rng.randint(2019, 2026)}."
        for _ in range(N_RECORDS)
    ]
    return (
        "Inspection records:\n" + "\n".join(records) + "\n\n"
        "Write a detailed maintenance report of at least 400 words. For each section, explain "
        "its condition, the likely cause and the repair you recommend, most urgent first."
    )


async def one_request(client, model, prompt):
    t0 = time.perf_counter()
    first, n_chunks, usage = None, 0, None
    stream = await client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=MAX_TOKENS,
        stream=True,
        stream_options={"include_usage": True},
    )
    async for chunk in stream:
        if chunk.usage:
            usage = chunk.usage
        if chunk.choices and chunk.choices[0].delta.content:
            if first is None:
                first = time.perf_counter()          # first token arrived
            n_chunks += 1
    end = time.perf_counter()
    if first is None:
        raise RuntimeError("no tokens received")

    n_out = usage.completion_tokens if usage else n_chunks   # fallback: ~1 token per chunk
    return {
        "ttft_s": first - t0,
        "latency_s": end - t0,
        "prompt_tokens": usage.prompt_tokens if usage else None,
        "output_tokens": n_out,
        "decode_tok_s": (n_out - 1) / (end - first) if n_out > 1 else None,
    }


async def run_level(client, model, concurrency, num_requests, same_prompt):
    todo = list(range(num_requests))
    results = []

    async def worker():
        while todo:
            i = todo.pop()
            seed = 0 if same_prompt else concurrency * 100_000 + i
            try:
                results.append(await one_request(client, model, make_prompt(seed)))
            except Exception as e:                   # keep going, count it as an error
                results.append({"error": repr(e)})

    t0 = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return results, time.perf_counter() - t0


def summarize(results, wall_s):
    ok = [r for r in results if "error" not in r]
    if not ok:
        return {"requests_ok": 0, "errors": len(results)}

    def pct(key, q):
        vals = [r[key] for r in ok if r[key] is not None]
        return round(float(np.percentile(vals, q)), 3)

    out_tokens = sum(r["output_tokens"] for r in ok)
    prompts = [r["prompt_tokens"] for r in ok if r["prompt_tokens"]]
    return {
        "requests_ok": len(ok),
        "errors": len(results) - len(ok),
        "prompt_tokens_avg": round(sum(prompts) / len(prompts)) if prompts else None,
        "output_tokens_avg": round(out_tokens / len(ok)),
        "ttft_p50_s": pct("ttft_s", 50),
        "ttft_p95_s": pct("ttft_s", 95),
        "latency_p50_s": pct("latency_s", 50),
        "latency_p95_s": pct("latency_s", 95),
        "decode_tok_s_p50": round(pct("decode_tok_s", 50), 1),
        "throughput_tok_s": round(out_tokens / wall_s, 1),
        "requests_per_s": round(len(ok) / wall_s, 2),
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", choices=SERVERS, default="vllm")
    ap.add_argument("--model", required=True)
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--num-requests", type=int, default=60)
    ap.add_argument("--same-prompt", action="store_true",
                    help="send the identical prompt every time (tests prefix caching)")
    args = ap.parse_args()

    client = AsyncOpenAI(base_url=SERVERS[args.server], api_key="not-needed", timeout=600)

    print("warm-up ...")
    for s in (9_000_001, 9_000_002):
        await one_request(client, args.model, make_prompt(s))

    summaries, raw = {}, {}
    for c in args.levels:
        print(f"concurrency {c}: {args.num_requests} requests ...")
        results, wall = await run_level(client, args.model, c, args.num_requests, args.same_prompt)
        summaries[c] = summarize(results, wall)
        raw[c] = results

    cols = ["requests_ok", "errors", "prompt_tokens_avg", "output_tokens_avg",
            "ttft_p50_s", "ttft_p95_s", "latency_p50_s", "latency_p95_s",
            "decode_tok_s_p50", "throughput_tok_s", "requests_per_s"]
    names = ["ok", "err", "in_tok", "out_tok", "ttft50", "ttft95",
             "lat50", "lat95", "tok/s/usr", "tot_tok/s", "req/s"]
    print("\nconc " + " ".join(f"{n:>9}" for n in names))
    for c, s in summaries.items():
        print(f"{c:>4} " + " ".join(f"{str(s.get(k, '-')):>9}" for k in cols))

    s1 = summaries.get(1, {})
    if s1.get("latency_p50_s") and not args.same_prompt:
        verdict = "PASS" if s1["latency_p50_s"] < 5 else "FAIL"
        print(f"\nExit check (1 request, ~{s1['prompt_tokens_avg']} in / ~{s1['output_tokens_avg']} out): "
              f"p50 latency {s1['latency_p50_s']} s -> {verdict} (target < 5 s)")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = args.model.replace("/", "_").replace(":", "_") + ("_sameprompt" if args.same_prompt else "")
    out = Path(f"results/load_{args.server}_{tag}_{stamp}.json")
    out.write_text(json.dumps({"args": vars(args), "summary": summaries, "raw": raw}, indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    asyncio.run(main())