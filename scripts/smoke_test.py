import os, time
from llmlingua import PromptCompressor

MODEL = os.path.expanduser("~/llmlingua2/models/llmlingua-2-xlm-roberta-large-meetingbank")
TEXT = open(os.path.expanduser("~/llmlingua2/LLMLingua/README.md")).read()[:8000]

comp = PromptCompressor(model_name=MODEL, use_llmlingua2=True, device_map="cuda")
comp.compress_prompt(TEXT[:500], rate=0.5)  # warm-up: the first call is slower and would skew timings

for rate in [0.5, 0.33, 0.2]:
    t0 = time.time()
    out = comp.compress_prompt(TEXT, rate=rate,
                               force_tokens=['\n', '.', '!', '?', ','])
    dt = time.time() - t0
    print(f"\n=== target rate {rate} ===")
    print(f"origin tokens: {out['origin_tokens']}  compressed: {out['compressed_tokens']}  "
          f"actual ratio: {out['ratio']}  time: {dt:.2f}s")
    print(out["compressed_prompt"][:400])
