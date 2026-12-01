"""Load the versioned system prompt from backend/prompts/system.md."""

import re
from functools import lru_cache
from pathlib import Path

# backend/prompts locally; /srv/prompts in the Docker image (copied next to app/).
PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "system.md"

_VERSION_LINE = re.compile(r"\A<!--\s*prompt-version:\s*(\S+)\s*-->\s*\n")


@lru_cache
def load_system_prompt(path: Path = PROMPT_PATH) -> tuple[str, str]:
    """Return (prompt text, version). The version comment is stripped from the text."""
    raw = path.read_text(encoding="utf-8")
    match = _VERSION_LINE.match(raw)
    if match is None:
        raise ValueError(f"{path} must start with <!-- prompt-version: ... -->")
    return raw[match.end() :].strip(), match.group(1)
