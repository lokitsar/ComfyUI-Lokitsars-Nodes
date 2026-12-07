"""Local Prompt Enhancer credentials. Never return credentials to the browser."""

import hashlib
import ipaddress
import threading
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from dotenv import dotenv_values, set_key


ENV_FILE = Path(__file__).parent / ".env"
KEY_LOCK = threading.Lock()
DEFAULT_CONNECTIONS = {
    "http://localhost:11434/v1": "OLLAMA_API_KEY",
    "https://openrouter.ai/api/v1": "OPENROUTER_API_KEY",
    "https://nano-gpt.com/api/v1": "NANOGPT_API_KEY",
    "http://localhost:5001/v1": "KOBOLD_API_KEY",
    "http://127.0.0.1:8080/v1": "POLYSTRATA_API_KEY",
}


def key_variable(api_url):
    parts = urlsplit(api_url.strip().rstrip("/"))
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("Use an HTTP(S) API base URL without credentials, query, or fragment.")
    normalized = urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), "", ""))
    if normalized in DEFAULT_CONNECTIONS:
        return DEFAULT_CONNECTIONS[normalized]
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24].upper()
    return f"PROMPT_ENHANCER_KEY_{digest}"


def get_key(api_url):
    variable = key_variable(api_url)
    # Re-read every time so manual edits apply without restarting ComfyUI.
    with KEY_LOCK:
        values = dotenv_values(ENV_FILE, interpolate=False) if ENV_FILE.exists() else {}
    return (values.get(variable) or "").strip()


def save_key(api_url, key):
    variable = key_variable(api_url)
    key = key.strip()
    if not key or any(char in key for char in "\r\n\0"):
        raise ValueError("Enter a non-empty, single-line API key.")
    with KEY_LOCK:
        if not ENV_FILE.exists():
            ENV_FILE.touch(mode=0o600)
        set_key(str(ENV_FILE), variable, key, quote_mode="always")
    return variable


def local_request(request):
    try:
        if not ipaddress.ip_address(request.remote).is_loopback:
            return False
    except (ValueError, TypeError):
        return False
    origin = request.headers.get("Origin")
    return not origin or urlsplit(origin).netloc == request.host
