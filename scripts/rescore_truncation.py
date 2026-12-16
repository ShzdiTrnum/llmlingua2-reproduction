"""Truncation-controlled re-scoring of MeetingBank QA (LLMLingua-2 reproduction, Mistral-7B-v0.1).
Uses the official qa_score + first-line truncation from LLMLingua's metrics.py."""
import json, sys, random
import tiktoken

EV = "/home/user/llmlingua2/LLMLingua/experiments/llmlingua2/evaluation"
sys.path.insert(0, EV)
from metrics import qa_score  # official metric

R = "/home/user/llmlingua2/LLMLingua/results/meetingbank_short/"
LIMIT = 6300  # n_max_token 6400 - n_max_token_ans 100
enc = tiktoken.encoding_for_model("gpt-4")

def load(p):
    d = json.load(open(p))
    return {int(k): v for k, v in d.items()} if isinstance(d, dict) else {int(s["idx"]): s for s in d}

src = {
    "origin":  (load(R + "origin/meetingbank_test_3qa_pairs_summary_formated.json"), "prompt"),
    "comp33":  (load(R + "llmlingua2/compression_ratio33_meetingbank_test_3qa_pairs_summary_formated.json"), "compressed_prompt"),
    "noforce": (load(R + "llmlingua2/ablation_noforce_ratio33_meetingbank_test_3qa_pairs_summary_formated.json"), "compressed_prompt"),
}
ans = {
    "origin":  load(R + "origin/mistral_answer/answer_origin_meetingbank_test_3qa_pairs_summary_formated.json"),
    "comp33":  load(R + "llmlingua2/mistral_answer/answer_ratio33_meetingbank_test_3qa_pairs_summary_formated.json"),
    "noforce": load(R + "llmlingua2/mistral_answer/answer_noforce_ratio33.json"),
}

# which meetings were truncated in each condition
trunc = {k: {i for i, s in d.items() if len(enc.encode(s[key])) > LIMIT} for k, (d, key) in src.items()}

# per-question scores, exactly like evaluate_with_gt (first line, official qa_score)
def per_question(a):
    out = {}
    for i, s in a.items():
        for j, (gold, pred) in enumerate(zip(s["answers"], s["model_answers"])):
            pred = pred.lstrip("\n").split("\n")[0].strip()
            out[(i, j)] = qa_score(pred, [gold])
    return out

S = {k: per_question(v) for k, v in ans.items()}

def score(k, meetings):
    keys = [q for q in S[k] if q[0] in meetings]
    return 100 * sum(S[k][q] for q in keys) / len(keys), len(keys)

def boot_diff(a, b, meetings, n=2000, seed=0):
    rng = random.Random(seed)
    meetings = sorted(meetings)
    per_m = {i: [S[a][q] - S[b][q] for q in S[a] if q[0] == i] for i in meetings}
    diffs = []
    for _ in range(n):
        sample = [rng.choice(meetings) for _ in meetings]
        vals = [v for i in sample for v in per_m[i]]
        diffs.append(100 * sum(vals) / len(vals))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n)]

all_m = set(ans["origin"])
clean = all_m - trunc["origin"] - trunc["comp33"] - trunc["noforce"]
out = {}

print("== 1. Sanity check: full-set scores (must match logs 65.816 / 73.434 / 68.175) ==")
for k in S:
    sc, nq = score(k, set(ans[k])); out[f"full_{k}"] = sc
    print(f"  {k:8s} meetings={len(ans[k])}  questions={nq}  qa_score={sc:.3f}  truncated={len(trunc[k])}")

print(f"\n== 2. Truncation-free subset: {len(clean)} meetings (none truncated in any condition) ==")
for k in S:
    sc, nq = score(k, clean); out[f"clean_{k}"] = sc
    print(f"  {k:8s} questions={nq}  qa_score={sc:.3f}")

t = trunc["origin"]
print(f"\n== 3. The {len(t)} meetings truncated in the uncompressed run ==")
for k in ["origin", "comp33"]:
    sc, nq = score(k, t); out[f"origtrunc_{k}"] = sc
    print(f"  {k:8s} questions={nq}  qa_score={sc:.3f}")

print("\n== 4. Paired bootstrap 95% CI for comp33 - origin (resampling meetings) ==")
for name, m in [("full set", all_m), ("truncation-free", clean)]:
    lo, hi = boot_diff("comp33", "origin", m)
    d = score("comp33", m)[0] - score("origin", m)[0]
    out[f"diff_{name}"] = [d, lo, hi]
    print(f"  {name:16s} diff={d:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]")

json.dump(out, open("/home/user/llmlingua2/results/rescore_truncation.json", "w"), indent=2)
print("\nsaved -> ~/llmlingua2/results/rescore_truncation.json")
