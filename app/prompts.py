"""Prompt versioning — content-addressable hashing of prompt templates.

Prompts live in `prompts/<name>.txt`. We load + hash at import time and expose
PROMPT_TEXT (the active prompt) and PROMPT_VERSION (12-char SHA-256 prefix).

API and eval responses include PROMPT_VERSION so comparison across configs
can be trusted — if v1 was used for baseline and v2 for hybrid_rerank, the
comparison is contaminated.

To roll a new version: save the new template as `prompts/answer_v2.txt` and
change ACTIVE_VERSION below. Old versions remain on disk for diffing in git.
"""
import hashlib
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
ACTIVE_VERSION = "answer_v1"


def load_prompt(name: str) -> tuple[str, str]:
    """Load prompt template and compute a 12-char SHA-256 prefix version tag."""
    path = PROMPTS_DIR / f"{name}.txt"
    text = path.read_text()
    version_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return text, f"{name}@{version_hash}"


PROMPT_TEXT, PROMPT_VERSION = load_prompt(ACTIVE_VERSION)
