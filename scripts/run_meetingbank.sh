#!/usr/bin/env bash
# Commands used for the MeetingBank part of this reproduction, in order.
# Run interactively (inside tmux); generation steps take 1.5-2 h each.
set -e
REPO=~/llmlingua2/LLMLingua
EV=$REPO/experiments/llmlingua2/evaluation
RES=$REPO/results/meetingbank_short
COMP=~/llmlingua2/models/llmlingua-2-xlm-roberta-large-meetingbank   # folder name must contain "xlm-roberta-large"

# 0) install the vLLM-backed utils.py
cp patches/utils_vllm.py $EV/utils.py

# 1) data
hf download microsoft/MeetingBank-QA-Summary --repo-type dataset --local-dir ~/llmlingua2/data/MeetingBank-QA-Summary
python scripts/convert_meetingbank.py

# 2) compression (single quotes: avoids bash history expansion of "!")
cd $EV
python compress.py --load_origin_from $RES/origin/meetingbank_test_3qa_pairs_summary_formated.json \
  --model_name $COMP --compression_rate 0.33 --force_tokens '\n,?,!,.' \
  --save_path $RES/llmlingua2/compression_ratio33_meetingbank_test_3qa_pairs_summary_formated.json
# ablation: same, without --force_tokens -> ablation_noforce_ratio33_meetingbank_test_3qa_pairs_summary_formated.json

# 3) vLLM server (separate env, separate tmux window)
# conda activate vllm
# CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server --model ~/llmlingua2/models/Mistral-7B-v0.1 \
#   --served-model-name mistral-7b-v0.1 --dtype bfloat16 --max-model-len 8192 --seed 42 --port 8000

# 4) QA (n_max_token 6400 -> transcripts cut at 6300 tiktoken tokens)
python eval_meetingbank_qa.py --load_prompt_from $RES/llmlingua2/compression_ratio33_meetingbank_test_3qa_pairs_summary_formated.json \
  --load_key compressed_prompt --model_name_or_path mistral-7b-v0.1 --n_max_token 6400 \
  --save_path $RES/llmlingua2/mistral_answer/answer_ratio33_meetingbank_test_3qa_pairs_summary_formated.json
python eval_meetingbank_qa.py --load_prompt_from $RES/origin/meetingbank_test_3qa_pairs_summary_formated.json \
  --load_key prompt --model_name_or_path mistral-7b-v0.1 --n_max_token 6400 \
  --save_path $RES/origin/mistral_answer/answer_origin_meetingbank_test_3qa_pairs_summary_formated.json
python eval_meetingbank_qa.py --load_prompt_from $RES/llmlingua2/ablation_noforce_ratio33_meetingbank_test_3qa_pairs_summary_formated.json \
  --load_key compressed_prompt --model_name_or_path mistral-7b-v0.1 --n_max_token 6400 \
  --save_path $RES/llmlingua2/mistral_answer/answer_noforce_ratio33.json

# 5) summarization (n_max_token 6600 -> transcripts cut at 6200; BERTScore on CPU)
CUDA_VISIBLE_DEVICES="" python eval_meetingbank_summary.py --load_prompt_from $RES/llmlingua2/compression_ratio33_meetingbank_test_3qa_pairs_summary_formated.json \
  --load_key compressed_prompt --model_name_or_path mistral-7b-v0.1 --n_max_token 6600 \
  --save_path $RES/llmlingua2/mistral_summary/answer_summary_ratio33.json
CUDA_VISIBLE_DEVICES="" python eval_meetingbank_summary.py --load_prompt_from $RES/origin/meetingbank_test_3qa_pairs_summary_formated.json \
  --load_key prompt --model_name_or_path mistral-7b-v0.1 --n_max_token 6600 \
  --save_path $RES/origin/mistral_summary/answer_summary_origin.json

# 6) analysis + export
cd - && python scripts/rescore_truncation.py && python scripts/export_results.py
