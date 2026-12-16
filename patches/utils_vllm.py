# Modified from Microsoft's LLMLingua utils.py (MIT License).
# Change: query a local vLLM OpenAI-compatible server instead of Azure OpenAI.
# Function names, arguments, sampling settings and return values are unchanged.
import os
from time import sleep

import requests
import tiktoken

VLLM_BASE = os.environ.get("VLLM_BASE", "http://localhost:8000/v1")


class _VLLMClient:
    def __init__(self, chat_completion):
        self.url = f"{VLLM_BASE}/chat/completions" if chat_completion else f"{VLLM_BASE}/completions"

    def create(self, engine, **request):
        request["model"] = engine
        r = requests.post(self.url, json=request, timeout=600)
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        return r.json()


def query_llm(prompt, model, model_name, max_tokens, tokenizer=None,
              chat_completion=False, **kwargs):
    SLEEP_TIME_FAILED = 10
    MAX_RETRIES = 5  # original retried forever; capped so a dead server can't hang a run silently

    request = {
        "temperature": kwargs.get("temperature", 0.0),
        "top_p": kwargs.get("top_p", 1.0),
        "seed": kwargs.get("seed", 42),
        "max_tokens": max_tokens,
        "n": 1,
        "stream": False,
    }
    if chat_completion:
        request["messages"] = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
    else:
        request["prompt"] = prompt

    for attempt in range(MAX_RETRIES):
        response = None
        try:
            response = model.create(engine=model_name, **request)
            return (response["choices"][0]["message"]["content"]
                    if chat_completion else response["choices"][0]["text"])
        except Exception as e:
            print(f"[attempt {attempt+1}/{MAX_RETRIES}] error: {e}, response: {response}")
            sleep(SLEEP_TIME_FAILED)
    raise RuntimeError("vLLM server did not answer after retries")


def load_model_and_tokenizer(model_name_or_path, chat_completion=False):
    model = _VLLMClient(chat_completion)
    tokenizer = tiktoken.encoding_for_model("gpt-4")  # unchanged from original
    return model, tokenizer
