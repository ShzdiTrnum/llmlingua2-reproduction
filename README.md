# Reproducing LLMLingua-2 with a free, local LLM (Mistral-7B + vLLM)

Independent reproduction of **LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic Prompt Compression**
(Pan et al., Findings of ACL 2024, [arXiv:2403.12968](https://arxiv.org/abs/2403.12968)), using the official code
([microsoft/LLMLingua](https://github.com/microsoft/LLMLingua), commit `2c6af3f`) and the paper's open-source setting
(**Table 4: Mistral-7B-v0.1 as the target LLM**), with no paid APIs.

**Outcome in brief:** MeetingBank reproduces (QA within 3 points of the paper, ROUGE-1 within 0.4; compression still beats the full prompt on meetings that were never truncated). LongBench single-document QA does **not** reproduce: the compressed prompt scores 2.8 points *below* the original prompt on average, mainly because of the Chinese task.

![Paper vs. this reproduction](figures/results_vs_paper.png)

## Setup
- 1× NVIDIA RTX 6000 Ada (48 GB), driver 535 (CUDA ≤ 12.2)
- Compressor: `microsoft/llmlingua-2-xlm-roberta-large-meetingbank` (released checkpoint)
- Target LLM: `mistralai/Mistral-7B-v0.1`, bf16, served with **vLLM 0.6.3.post1** (`--max-model-len 8192`, greedy decoding, seed 42)
- Data: `microsoft/MeetingBank-QA-Summary` test set (862 meetings, 2,586 QA pairs)
- Two environments (`env/`): `lingua` (torch 2.5.1+cu121, transformers 4.57.6) and `vllm` (torch 2.4.0+cu121)

## Results — MeetingBank (Mistral-7B-v0.1)

| Method | Avg tokens | Ratio | QA (paper) | QA (ours) | ROUGE-1 (paper) | ROUGE-1 (ours) |
|---|---|---|---|---|---|---|
| Original prompt | 3,003 | 1× | 66.95 | **65.82** | 26.26 | **26.35** |
| LLMLingua-2 | 970 → ours ~982 | 3.0× → ours 3.06× | 76.22 | **73.43** | 30.18 | **29.82** |
| LLMLingua-2, no forced tokens (ablation) | ~895 | 3.36× | – | 68.18 | – | – |

- The paper's main finding reproduces: with an 8k-context model, the **3×-compressed prompt beats the full transcript** on QA.
- ROUGE-1 matches the paper within 0.4 points; QA is 1.1–2.8 points lower (see deviations).

### Is the QA gain only an artifact of truncation?
With an 8k context, 108/862 full transcripts had to be truncated (17/862 compressed ones).
`scripts/rescore_truncation.py` re-scores with the official metric and a paired bootstrap over meetings (2,000 resamples):

| Subset | Full prompt | LLMLingua-2 | Δ [95% CI] |
|---|---|---|---|
| All 862 meetings | 65.82 | 73.43 | +7.62 [+5.84, +9.40] |
| 754 meetings never truncated | 70.03 | 75.73 | +5.70 [+3.80, +7.52] |
| 108 meetings truncated in the full-prompt run | 36.42 | 57.41 | +20.99 |

The gain shrinks but remains clearly positive when no truncation is involved.

### Summarization: the benefit depends on the metric

| Metric (×100) | Full prompt | LLMLingua-2 |
|---|---|---|
| ROUGE-1 | 26.35 | **29.82** |
| ROUGE-2 | **13.19** | 11.10 |
| ROUGE-L | 19.73 | **20.63** |
| BLEU | **10.20** | 7.92 |
| BERTScore-F1 | 85.10 | 85.49 |

The paper reports only ROUGE-1. Compressed prompts give higher ROUGE-1/L but lower ROUGE-2/BLEU (fewer exact multi-word phrases survive
compression); BERTScore is nearly unchanged. References are **GPT-4-written summaries** (`gpt4_summary`), and none of these metrics detect
hallucinated content — manual inspection found unsupported details in some model summaries.

### Compressor speed
Compressing 862 meetings (~3,000 tokens each) took 124.7 s of compression time (~0.14 s per meeting) on one RTX 6000 Ada.

## Results — LongBench single-document QA (Mistral-7B-v0.1)

750 questions from `THUDM/LongBench`: narrativeqa (200), qasper (200), multifieldqa_en (150), multifieldqa_zh (200).
Compression: `--target_token 2000` (official setting). Score: official `eval_longbench.py` — first line of the output,
token-level F1 (jieba for Chinese), macro-average over the 4 tasks.

| Task | Original prompt | LLMLingua-2 (2k target) | Δ |
|---|---|---|---|
| narrativeqa | 12.07 | 9.90 | −2.2 |
| qasper | 25.95 | **28.97** | +3.0 |
| multifieldqa_en | 38.31 | 35.42 | −2.9 |
| multifieldqa_zh | **34.96** | 25.84 | −9.1 |
| **Average** (paper) | **27.82** (24.5) | **25.03** (26.8) | −2.8 |
| English tasks only | 25.44 | 24.76 | −0.7 |

Average tokens (tiktoken): original 12,581 (paper 14,511), compressed 2,024 (paper 1,967) → 6.2× (paper 7.4×).

**The paper's LongBench finding (compressed > original with Mistral-7B) is not reproduced here.**
- Most of the gap comes from the Chinese task (−9.1). On the three English tasks the difference is small and mixed
  (qasper improves; narrativeqa and multifieldqa_en drop). The compressor was trained on English MeetingBank data,
  which may explain the Chinese drop — a hypothesis, not tested here.
- The baselines likely differ: original prompts were middle-truncated to fit the 8k context, so our baseline sees up to
  ~5,800 tokens versus ~2,000 for the compressed prompt. The paper does not state how original prompts were truncated for Mistral-7B.
- No significance test on LongBench yet; with 150–200 questions per task, differences of 2–3 points may be noise.

## Deviations from the paper (please read)
1. **Target LLM access:** the paper's GPT-3.5 tables are not reproduced (paid API). Only the Mistral-7B setting (Table 4) is.
2. **Context limit:** `--n_max_token` lowered from 8100 to **6400 (QA)** / **6600 (summary)** because Mistral-7B is served with an 8,192-token
   context and its tokenizer produces up to **1.24×** more tokens than tiktoken on MeetingBank. Same limits for every condition.
3. **LLM backend:** `evaluation/utils.py` was replaced by `patches/utils_vllm.py` (same function names, prompts and sampling: temperature 0,
   top_p 1, seed 42; retries capped at 5). Two runs (full-prompt QA and the ablation) shared the server concurrently, which can slightly alter greedy outputs.
4. **LongBench:** the formatted input file is not in the official repo; it was rebuilt from `THUDM/LongBench` (`scripts/convert_longbench.py`). Original prompts middle-truncated with `--n_max_token 5900` (Mistral/tiktoken token ratio up to 1.37). Compression was run with the vLLM server stopped (GPU memory).
5. **Not yet done:** retraining the compressor, other benchmarks (ZeroSCROLLS, GSM8K, BBH).

## Metrics (official code, unchanged)
- **QA:** model output cut to its first line; after SQuAD-style normalization, a question scores 1 if the gold answer is *contained* in the output.
  This is a lenient metric (long answers are not penalized; paraphrases fail).
- **Summarization:** first line of the output vs. the GPT-4 reference; BLEU, ROUGE (`evaluate`), BERTScore (roberta-large, run on CPU).

## Reproduction notes (things that broke)
- The local compressor folder name **must contain `xlm-roberta-large`** — LLMLingua picks its word-boundary rule from the model name.
- Pass `--force_tokens '\n,?,!,.'` in **single quotes** at an interactive prompt; double quotes trigger bash history expansion on `!` and silently give `force tokens: []`.
- transformers ≥ 5 needs torch ≥ 2.6, which has no cu121 build → use `transformers<5`; `datasets<4` to match `huggingface_hub<1`.
- vLLM 0.6.3 needs `pyairports` (install from GitHub; the PyPI release is empty) and `setuptools<81` (for `pkg_resources`).
- Output file names must contain `answer` — the eval scripts derive their list/metrics file names by replacing that word.

## How to reproduce
The exact upstream code is included as a git submodule at `third_party/LLMLingua` (commit `2c6af3f`). Clone with `git clone --recursive https://github.com/ShzdiTrnum/llmlingua2-reproduction.git`. The figure is regenerated with `python scripts/plot_results.py`.

**Note on paths:** `scripts/run_meetingbank.sh` and `scripts/run_longbench.sh` expect the upstream repo at `~/llmlingua2/LLMLingua` (where it was cloned during this work) and the compressor under `~/llmlingua2/models/`. Either use the same layout, or edit the variables at the top of each script (`REPO`, `EV`, `RES`, `COMP`) to point to `third_party/LLMLingua` and your own model folder.

See `scripts/run_meetingbank.sh` and `scripts/run_longbench.sh` (all commands in order), `env/` (exact package versions), `scripts/rescore_truncation.py`.

## Repository contents
- `results/meetingbank/`: metrics, compression statistics, model outputs (answers/summaries keyed by meeting `idx`) and the truncation re-scoring (`rescore_truncation.json`).
- `results/longbench/`: metrics and model outputs (predictions, gold answers, document lengths) for both conditions.
- `figures/`: paper-vs-reproduction chart, regenerated by `scripts/plot_results.py`.
- `third_party/LLMLingua`: the upstream code as a git submodule (commit `2c6af3f`).

Meeting transcripts, LongBench documents and compressed prompts are **not** redistributed; regenerate them from the public datasets.

## Credits
Method and evaluation code: Microsoft LLMLingua (MIT License). Dataset: MeetingBank / `microsoft/MeetingBank-QA-Summary`.
Reproduction by Turrnum Shahzadi (Tara), Tokyo Metropolitan University.
