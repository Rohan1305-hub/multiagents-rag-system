import os

from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN", "").strip()
MODEL_NAME = os.getenv("MODEL_NAME", "openai/gpt-oss-20b").strip()


def validate_config(require_hf_token=False):
    missing = []

    if require_hf_token and not HF_TOKEN:
        missing.append("HUGGINGFACEHUB_API_TOKEN")

    if missing:
        missing_list = ", ".join(missing)
        raise ValueError(
            f"Missing required environment variables: {missing_list}. "
            "Set them in your .env file before running the app."
        )
