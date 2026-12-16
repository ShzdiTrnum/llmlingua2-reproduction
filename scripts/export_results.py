"""Collect metrics + model outputs into the repo (transcripts are NOT copied)."""
import json, os, shutil
import tiktoken

R = os.path.expanduser("~/llmlingua2/LLMLingua/results/meetingbank_short/")
OUT = os.path.expanduser("~/llmlingua2-reproduction/results/meetingbank/")
os.makedirs(OUT, exist_ok=True)

def metrics_path(p):
    return os.path.join(os.path.dirname(p), os.path.basename(p).replace("answer", "metrics"))

runs = {
    "qa_origin":           (R + "origin/mistral_answer/answer_origin_meetingbank_test_3qa_pairs_summary_formated.json", "model_answers"),
    "qa_llmlingua2_r33":   (R + "llmlingua2/mistral_answer/answer_ratio33_meetingbank_test_3qa_pairs_summary_formated.json", "model_answers"),
    "qa_noforce_r33":      (R + "llmlingua2/mistral_answer/answer_noforce_ratio33.json", "model_answers"),
    "summ_origin":         (R + "origin/mistral_summary/answer_summary_origin.json", "model_summary"),
    "summ_llmlingua2_r33": (R + "llmlingua2/mistral_summary/answer_summary_ratio33.json", "model_summary"),
}
for name, (p, key) in runs.items():
    d = json.load(open(p))
    json.dump({k: {key: v[key]} for k, v in d.items()}, open(OUT + name + "_outputs.json", "w"), indent=1, ensure_ascii=False)
    if os.path.exists(metrics_path(p)):
        shutil.copy(metrics_path(p), OUT + name + "_metrics.json")
    print("exported", name)

enc = tiktoken.encoding_for_model("gpt-4")
def load(p):
    d = json.load(open(p)); return list(d.values()) if isinstance(d, dict) else d
orig = load(R + "origin/meetingbank_test_3qa_pairs_summary_formated.json")
o = sum(len(enc.encode(s["prompt"])) for s in orig)
stats = {"original_tokens_tiktoken": o, "n_meetings": len(orig)}
for name, f in [("llmlingua2_r33", "compression_ratio33_meetingbank_test_3qa_pairs_summary_formated.json"),
                ("noforce_r33", "ablation_noforce_ratio33_meetingbank_test_3qa_pairs_summary_formated.json")]:
    c = sum(len(enc.encode(s["compressed_prompt"])) for s in load(R + "llmlingua2/" + f))
    stats[name] = {"compressed_tokens": c, "ratio": round(o / c, 3), "avg_tokens_per_meeting": round(c / len(orig), 1)}
json.dump(stats, open(OUT + "compression_stats.json", "w"), indent=2)
print(json.dumps(stats, indent=2))
