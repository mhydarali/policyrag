"""Write a local Streamlit origin allowlist for the private phone demo."""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]


def public_origin(value: str) -> tuple[str, str, int] | None:
    if not value.strip():
        return None
    parsed = urlsplit(value.strip())
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("POLICYRAG_PUBLIC_ORIGIN must be one HTTPS origin without a path")
    return f"https://{parsed.netloc.lower()}", parsed.hostname, parsed.port or 443


def main() -> None:
    configured = public_origin(os.getenv("POLICYRAG_PUBLIC_ORIGIN", ""))
    origins = ["http://127.0.0.1:8502", "http://localhost:8502"]
    if configured:
        origins.append(configured[0])
    host, port = (configured[1], configured[2]) if configured else ("127.0.0.1", 8502)
    output = ROOT / ".streamlit" / "config.toml"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "[server]\n"
        "enableCORS = true\n"
        "enableXsrfProtection = true\n"
        f"corsAllowedOrigins = {json.dumps(origins)}\n\n"
        "[browser]\n"
        f"serverAddress = {json.dumps(host)}\n"
        f"serverPort = {port}\n"
        "gatherUsageStats = false\n\n"
        "[theme]\n"
        'base = "light"\n'
        'primaryColor = "#1d5a47"\n'
        'backgroundColor = "#fcfdfb"\n'
        'secondaryBackgroundColor = "#f2f6f0"\n'
        'textColor = "#19352f"\n',
        encoding="utf-8",
    )
    print(f"Configured Streamlit for {configured[0] if configured else 'local browser access'}")


if __name__ == "__main__":
    main()
