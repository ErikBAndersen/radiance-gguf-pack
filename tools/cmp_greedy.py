# cmp_greedy.py A.jsonl B.jsonl: per prompt, the first token where the two greedy runs part, the top-2 margin
# each side had there, and the mean |logprob difference| of the chosen tokens before it.
import json, sys
a = [json.loads(l) for l in open(sys.argv[1])]
b = [json.loads(l) for l in open(sys.argv[2])]
for ra, rb in zip(a, b):
    ca, cb = ra["logprobs"]["content"], rb["logprobs"]["content"]
    n = min(len(ca), len(cb)); first = None; diffs = []
    for i in range(n):
        if ca[i]["id"] != cb[i]["id"]:
            first = i; break
        diffs.append(abs(ca[i]["logprob"] - cb[i]["logprob"]))
    def margin(c):
        t = sorted((x["logprob"] for x in c["top_logprobs"]), reverse=True)
        return t[0] - t[1] if len(t) > 1 else float("nan")
    md = sum(diffs) / len(diffs) if diffs else 0.0
    mx = max(diffs) if diffs else 0.0
    if first is None:
        print(f"{ra['prompt'][:32]!r}: identical {n} tokens; |dlogprob| mean {md:.4f} max {mx:.4f}")
    else:
        print(f"{ra['prompt'][:32]!r}: part at token {first} ({ca[first]['token']!r} vs {cb[first]['token']!r}); "
              f"top-2 margin there A {margin(ca[first]):.4f} B {margin(cb[first]):.4f}; before it |dlogprob| mean {md:.4f} max {mx:.4f}")
n = same = 0
for ra, rb in zip(a, b):
    for x, y in zip(ra["logprobs"]["content"], rb["logprobs"]["content"]):
        n += 1
        same += [(t["id"], t["logprob"]) for t in x["top_logprobs"]] == [(t["id"], t["logprob"]) for t in y["top_logprobs"]]
print(f"positions compared {n}; top-5 ids and logprobs bit-equal at {same}")
