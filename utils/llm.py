from config import HF_TOKEN, MODEL_NAME

try:
    from huggingface_hub import InferenceClient
except Exception:
    InferenceClient = None

try:
    from langchain_core.runnables import RunnableLambda
except Exception:
    RunnableLambda = None


def _fallback_response(_input):
    return (
        "LLM unavailable. Falling back to extractive generation. "
        "Please configure a valid Hugging Face token to enable model-based responses."
    )


def _coerce_prompt(value):
    if hasattr(value, "to_string"):
        try:
            return value.to_string()
        except Exception:
            pass
    return str(value)


def _extract_chat_text(response):
    if hasattr(response, "choices") and response.choices:
        message = getattr(response.choices[0], "message", None)
        if message is not None:
            content = getattr(message, "content", "")
            if isinstance(content, str):
                return content
    return str(response)


def get_llm():
    client = None

    if HF_TOKEN and InferenceClient is not None:
        try:
            client = InferenceClient(model=MODEL_NAME, token=HF_TOKEN)
        except Exception:
            client = None

    def _safe_invoke(prompt_input):
        if client is None:
            return _fallback_response(prompt_input)

        prompt_text = _coerce_prompt(prompt_input)

        try:
            if hasattr(client, "chat_completion"):
                response = client.chat_completion(
                    messages=[{"role": "user", "content": prompt_text}],
                    max_tokens=256,
                    temperature=0.2,
                )
                return _extract_chat_text(response)

            result = client.text_generation(
                prompt_text,
                max_new_tokens=256,
                temperature=0.2,
            )
            return result if isinstance(result, str) else str(result)
        except Exception:
            return _fallback_response(prompt_input)

    if RunnableLambda is not None:
        return RunnableLambda(_safe_invoke)

    return _safe_invoke
