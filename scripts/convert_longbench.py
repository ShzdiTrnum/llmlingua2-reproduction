"""Build longbench_test_single_doc_qa_formated.json for LLMLingua's eval_longbench.py
from THUDM/LongBench data.zip (single-doc QA: narrativeqa, qasper, multifieldqa_en, multifieldqa_zh)."""
import json, os

SRC = os.path.expanduser("~/llmlingua2/data/LongBench/data")
DST = os.path.expanduser("~/llmlingua2/LLMLingua/results/longbench/origin/longbench_test_single_doc_qa_formated.json")
TASKS = ["narrativeqa", "qasper", "multifieldqa_en", "multifieldqa_zh"]

out, idx = [], 0
for task in TASKS:
    for line in open(os.path.join(SRC, f"{task}.jsonl"), encoding="utf-8"):
        s = json.loads(line)
        out.append({"idx": idx, "task": task, "question": s["input"], "prompt": s["context"],
                    "answers": s["answers"], "all_classes": s["all_classes"], "length": s["length"],
                    "_id": s["_id"]})
        idx += 1
os.makedirs(os.path.dirname(DST), exist_ok=True)
json.dump(out, open(DST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(out), "samples ->", DST)
for t in TASKS:
    print(f"  {t}: {sum(s['task'] == t for s in out)}")
