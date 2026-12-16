"""Convert microsoft/MeetingBank-QA-Summary (parquet) into the JSON format expected by
LLMLingua's experiments/llmlingua2/evaluation scripts."""
import json, os, sys
import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/llmlingua2/data/MeetingBank-QA-Summary/data/test-00000-of-00001.parquet")
dst = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(
    "~/llmlingua2/LLMLingua/results/meetingbank_short/origin/meetingbank_test_3qa_pairs_summary_formated.json")

df = pd.read_parquet(src)
out = [{"idx": int(r["idx"]), "prompt": r["prompt"],
        "QA_pairs": [{"question": q["question"], "answer": q["answer"]} for q in r["QA_pairs"]],
        "summary": r["summary"], "gpt4_summary": r["gpt4_summary"]} for _, r in df.iterrows()]
os.makedirs(os.path.dirname(dst), exist_ok=True)
json.dump(out, open(dst, "w"), indent=2, ensure_ascii=False)
print(len(out), "meetings,", sum(len(s["QA_pairs"]) for s in out), "QA pairs ->", dst)
