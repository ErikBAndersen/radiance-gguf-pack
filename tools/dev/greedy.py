# greedy.py URL KEY OUT.jsonl: four fixed prompts, /v1/completions, temperature 0, 48 tokens, top-5 logprobs.
# The first request after a server start is a discarded warm-up (sage A/B rule).
import json, sys, urllib.request
url, key, out = sys.argv[1], sys.argv[2], sys.argv[3]
model = sys.argv[4] if len(sys.argv) > 4 else "smollm2"
prompts = [
    "The capital of France is",
    "Here is a Python function that returns the factorial of n:\n\ndef factorial(n):",
    "<|im_start|>user\nWhat is 17 times 23?<|im_end|>\n<|im_start|>assistant\n",
    "Once upon a time, in a small village by the sea,",
]
def ask(p, n=48):
    body = {"model": model, "prompt": p, "max_tokens": n, "temperature": 0, "logprobs": 5,
            "seed": 0, "top_k": 1}
    rq = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(),
                                headers={"Content-Type": "application/json",
                                         "Authorization": "Bearer " + key})
    with urllib.request.urlopen(rq, timeout=600) as r:
        return json.load(r)
ask("warm-up", 4)
with open(out, "w") as f:
    for p in prompts:
        r = ask(p)
        c = r["choices"][0]
        f.write(json.dumps({"prompt": p, "text": c["text"], "logprobs": c.get("logprobs"),
                            "usage": r.get("usage")}) + "\n")
        print(repr(p[:40]), "->", repr(c["text"][:200]))
