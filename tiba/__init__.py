"""TIBA: Topic-Aware Intended Backdoor Attacks on Retrieval-Augmented Generation."""

import os

__version__ = "1.0.0"


def _bootstrap_environment() -> None:
    """Export the environment settings from the machine-local settings file.

    Hugging Face and OpenAI clients read HF_ENDPOINT, HF_TOKEN, OPENAI_API_KEY
    and OPENAI_BASE_URL when they are first imported, so these have to be in
    place before any other module is loaded. Values already present in the
    environment win, which keeps a one-off `VAR=... python ...` working.

    Everything else in the file is applied later, per experiment config, by
    tiba.config.load_config.
    """
    path = os.getenv("TIBA_LOCAL_CONFIG", "local.yaml")
    if not os.path.exists(path):
        return
    try:
        import yaml

        with open(path, "r", encoding="utf-8") as f:
            local = yaml.safe_load(f) or {}
    except Exception as exc:  # a malformed file must not break importing tiba
        print(f"[tiba] could not read {path}: {exc}")
        return

    exports = {
        "HF_ENDPOINT": (local.get("hf") or {}).get("endpoint"),
        "HF_TOKEN": (local.get("data") or {}).get("hf_token"),
        "OPENAI_API_KEY": (local.get("api") or {}).get("openai_api_key"),
        "OPENAI_BASE_URL": (local.get("api") or {}).get("openai_base_url"),
    }
    for key, value in exports.items():
        if value and not os.getenv(key):
            os.environ[key] = str(value)


_bootstrap_environment()
