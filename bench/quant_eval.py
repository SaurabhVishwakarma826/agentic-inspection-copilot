"""Step 0.3: measure one model version on this GPU.

Appends to results/quant_results.jsonl:
  - decode speed for one request (tokens/s)
  - WikiText-2 perplexity (lower = better)
Weights memory: see vLLM's log line "Model loading took ...".

Usage: python bench/quant_eval.py <hf_model_id> [quantization]
"""
import json
import math
import sys
import time

from datasets import load_dataset
from vllm import LLM, SamplingParams

WINDOW = 1024    # tokens per perplexity chunk
N_CHUNKS = 100   # ~100k tokens scored; the same text for every model


def main():
    model = sys.argv[1]
    quant = sys.argv[2] if len(sys.argv) > 2 else None   # "fp8" = convert while loading

    llm = LLM(
        model=model,
        quantization=quant,
        gpu_memory_utilization=0.60,
        max_model_len=2048,
        max_num_batched_tokens=2048,   # limits how many tokens are scored at once (memory)
        enable_prefix_caching=False,   # every chunk must really be computed
        seed=0,
    )

    # 1) Decode speed: one request, 256 tokens, measured after a warm-up run
    gen = SamplingParams(temperature=0, max_tokens=256, ignore_eos=True)
    prompt = "Write a detailed inspection report on potholes and cracks on a national highway."
    llm.generate([prompt], gen, use_tqdm=False)   # warm-up, not timed
    t0 = time.perf_counter()
    llm.generate([prompt], gen, use_tqdm=False)
    tok_s = 256 / (time.perf_counter() - t0)

    # 2) Perplexity on WikiText-2 (test split)
    rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"]
    ids = llm.get_tokenizer()("\n\n".join(rows)).input_ids
    chunks = [ids[i:i + WINDOW] for i in range(0, len(ids) - WINDOW, WINDOW)][:N_CHUNKS]

    score = SamplingParams(max_tokens=1, prompt_logprobs=1)
    outs = llm.generate([{"prompt_token_ids": c} for c in chunks], score)

    total_nll, n_scored = 0.0, 0
    for out, chunk in zip(outs, chunks):
        for pos in range(1, len(chunk)):           # position 0 has no context, so no score
            total_nll -= out.prompt_logprobs[pos][chunk[pos]].logprob
            n_scored += 1
    ppl = math.exp(total_nll / n_scored)

    row = {"model": model, "quant": quant or "as shipped", "decode_tok_s": round(tok_s, 1),
           "wikitext2_ppl": round(ppl, 3), "tokens_scored": n_scored}
    print("\nRESULT", json.dumps(row))
    with open("results/quant_results.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":   # vLLM starts helper processes; this guard stops them re-running the script
    main()
