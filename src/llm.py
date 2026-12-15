"""Thin Gemini API wrapper with rate-limit retry and optional fallback model."""

import os
import re
import sys
import time
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv_file(path: Path) -> None:
    """Load simple KEY=VALUE lines from .env without requiring python-dotenv."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv_file(BASE_DIR / ".env")

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")

_client = None
_primary_disabled = False  # Avoid repeated 503/429 stalls within the same session


def get_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY belum diisi. Salin .env.example ke .env lalu isi API key Google AI Studio."
        )
    return key


def get_client():
    global _client
    if _client is None:
        from google import genai
        from google.genai import types

        # 25s timeout prevents SDK internal tenacity retries from hanging for minutes on 503
        _client = genai.Client(api_key=get_api_key(), http_options=types.HttpOptions(timeout=25_000))
    return _client


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "429",
            "503",
            "504",
            "resource_exhausted",
            "quota",
            "rate limit",
            "unavailable",
            "high demand",
            "overloaded",
            "deadline_exceeded",
            "timeout",
            "timed out",
        )
    )


def _parse_retry_delay(exc: Exception, default: float = 15.0) -> float:
    """Extract Google's suggested retryDelay seconds from 429 error text."""
    msg = str(exc)
    m = re.search(r"retry in (\d+(?:\.\d+)?)s|retryDelay['\"]?:\s*['\"]?(\d+)s", msg, flags=re.IGNORECASE)
    if m:
        val = float(m.group(1) or m.group(2))
        return min(val + 2.0, 65.0)
    return default


def generate_content(
    contents,
    *,
    system_instruction: str | None = None,
    tools=None,
    temperature: float = 0.2,
    model: str | None = None,
    allow_fallback: bool = True,
    max_retries: int = 3,
):
    """Call Gemini with fast fallback on 429/503 and automatic RPM wait on fallback."""
    global _primary_disabled
    from google.genai import types

    client = get_client()
    primary = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    fallback = os.getenv("GEMINI_FALLBACK_MODEL", FALLBACK_MODEL)
    if allow_fallback and _primary_disabled and fallback and fallback != primary:
        models_to_try = [fallback]
    else:
        models_to_try = [primary]
        if allow_fallback and fallback and fallback != primary:
            models_to_try.append(fallback)

    config_kwargs = {"temperature": temperature}
    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction
    if tools:
        config_kwargs["tools"] = tools
    config = types.GenerateContentConfig(**config_kwargs)

    last_exc = None
    for idx, mdl in enumerate(models_to_try):
        # Skip extra retries on primary when a fallback model is available
        retries = 0 if idx + 1 < len(models_to_try) else max_retries
        for attempt in range(retries + 1):
            try:
                if tools:
                    # Use Chat.send_message as recommended by google-genai for automatic function calling
                    chat = client.chats.create(model=mdl, config=config)
                    resp = chat.send_message(contents)
                else:
                    resp = client.models.generate_content(model=mdl, contents=contents, config=config)
                return resp, mdl
            except Exception as exc:
                last_exc = exc
                if _is_retryable_error(exc) and attempt < retries:
                    wait_s = _parse_retry_delay(exc, default=10.0 * (attempt + 1))
                    print(f"[LLM] {mdl} RPM/transient limit -> waiting {wait_s:.0f}s before retry...", flush=True)
                    time.sleep(wait_s)
                    continue
                if idx + 1 < len(models_to_try) and _is_retryable_error(exc):
                    _primary_disabled = True
                    print(f"[LLM] {mdl} unavailable/limit -> switching to {models_to_try[idx + 1]}", flush=True)
                    break
                raise
    raise last_exc


def embed_texts(texts: list[str], model: str | None = None) -> list[list[float]]:
    """Embed a list of strings using Gemini Embedding API."""
    client = get_client()
    mdl = model or os.getenv("EMBED_MODEL", EMBED_MODEL)
    resp = client.models.embed_content(model=mdl, contents=texts)
    return [list(e.values) for e in resp.embeddings]


if __name__ == "__main__":
    if "--list-models" in sys.argv:
        c = get_client()
        for m in c.models.list():
            name = getattr(m, "name", str(m))
            if any(k in name.lower() for k in ("gemini", "gemma", "embed")):
                print(name)
    else:
        print("Usage: python -m src.llm --list-models")
