"""Measure TTFT, decode speed and total latency for one streamed request."""
import time
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")

t0 = time.perf_counter()
stream = client.chat.completions.create(
    model="qwen7b",
    messages=[{"role": "user", "content": "Explain what the International Roughness Index (IRI) measures, in about 150 words."}],
    temperature=0,
    max_tokens=300,
    stream=True,                              # tokens arrive as they are made
    stream_options={"include_usage": True},   # last chunk carries token counts
)

first = None
usage = None
pieces = []
for chunk in stream:
    if chunk.usage:
        usage = chunk.usage
    if chunk.choices and chunk.choices[0].delta.content:
        if first is None:
            first = time.perf_counter()       # moment the first token arrived
        pieces.append(chunk.choices[0].delta.content)
end = time.perf_counter()

n_out = usage.completion_tokens
print("".join(pieces))
print(f"\nprompt tokens : {usage.prompt_tokens}")
print(f"output tokens : {n_out}")
print(f"TTFT          : {(first - t0) * 1000:.0f} ms")
print(f"decode speed  : {(n_out - 1) / (end - first):.1f} tokens/s")
print(f"total latency : {end - t0:.2f} s")
