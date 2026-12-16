#!/usr/bin/env bash
# LongBench single-doc QA commands used in this reproduction (run interactively, inside tmux).
set -e
EV=~/llmlingua2/LLMLingua/experiments/llmlingua2/evaluation
RES=~/llmlingua2/LLMLingua/results/longbench
COMP=~/llmlingua2/models/llmlingua-2-xlm-roberta-large-meetingbank

hf download THUDM/LongBench data.zip --repo-type dataset --local-dir ~/llmlingua2/data/LongBench
(cd ~/llmlingua2/data/LongBench && unzip -q data.zip)
python scripts/convert_longbench.py   # 750 samples: narrativeqa, qasper, multifieldqa_en, multifieldqa_zh

# compression: stop the vLLM server first (it reserves ~90% of GPU memory)
cd $EV
python compress.py --load_origin_from $RES/origin/longbench_test_single_doc_qa_formated.json \
  --model_name $COMP --target_token 2000 --force_tokens '\n,?,!,.' \
  --save_path $RES/llmlingua2/compression_target2000_longbench_test_single_doc_qa_formated.json

# restart vLLM, then evaluate (n_max_token 5900: Mistral/tiktoken ratio up to 1.37, 8,192-token context)
python eval_longbench.py --load_prompt_from $RES/llmlingua2/compression_target2000_longbench_test_single_doc_qa_formated.json \
  --load_key compressed_prompt --model_name_or_path mistral-7b-v0.1 --n_max_token 5900 \
  --save_path $RES/llmlingua2/mistral_answer/answer_target2000_longbench_single_doc.json
python eval_longbench.py --load_prompt_from $RES/origin/longbench_test_single_doc_qa_formated.json \
  --load_key prompt --model_name_or_path mistral-7b-v0.1 --n_max_token 5900 \
  --save_path $RES/origin/mistral_answer/answer_origin_longbench_single_doc.json
