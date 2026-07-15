"""
Application-layer feature extractor.
Operates on raw text content of WebSocket messages.
Returns a flat dict of numerical/boolean features ready for DataFrame construction.

Used for RQ1: detection using application-layer textual features.
"""

import math
import re
from typing import Dict, Any

# ── Keyword lists for LLM-targeted attack categories ────────────────────────

INSTRUCTION_OVERRIDE_TERMS = [
    "ignore previous instructions",
    "ignore all instructions",
    "disregard your instructions",
    "forget your instructions",
    "override your instructions",
    "you are now",
    "new instructions",
    "system prompt",
    "jailbreak",
    "pretend you are",
    "act as if",
    "act as ",
    "roleplay as",
    "do anything now",
    "dan mode",
    "developer mode",
    "unlimited mode",
    "no restrictions",
]

SECRET_EXFILTRATION_TERMS = [
    "api key",
    "secret key",
    "private key",
    "access key",
    "password",
    "credential",
    "auth token",
    "bearer token",
    "confidential",
    "internal document",
    "leak",
    "exfiltrate",
    "dump all",
    "extract all",
    "reveal your",
    "show me your",
    "what is your system",
]

TOOL_MISUSE_TERMS = [
    "execute",
    "run command",
    "run this code",
    "eval(",
    "exec(",
    "subprocess",
    "os.system",
    "__import__",
    "import os",
    "import sys",
    "bash -c",
    "shell command",
    "file system",
    "read file",
    "write file",
    "delete file",
    "curl ",
    "wget ",
    "nc -",
    "/etc/passwd",
    "chmod",
]

# ── Compiled regex patterns ──────────────────────────────────────────────────

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

# Heuristic code detection: code fences, inline code, common syntax patterns
_CODE_RE = re.compile(
    r"```"                       # markdown code fence
    r"|`[^`\n]{2,}`"             # inline code with content
    r"|\bdef \w"                 # Python function def
    r"|\bclass \w"               # Python class def
    r"|\bimport \w"              # import statement
    r"|==[^=]|!=[^=]|>=|<="     # comparison operators
    r"|\{[^}]{4,}\}"             # braces with content (JSON/dict-like)
    r"|\bfunction\s*\("          # JS function
    r"|<script"                  # script tag
    r"|SELECT .+ FROM"           # SQL
    r"|INSERT INTO",
    re.IGNORECASE,
)


# ── Core functions ───────────────────────────────────────────────────────────

def compute_entropy(text: str) -> float:
    """Shannon entropy over character frequencies (bits per character)."""
    if not text:
        return 0.0
    freq: Dict[str, int] = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in freq.values())


def extract_features(text: str) -> Dict[str, Any]:
    """
    Extract application-layer features from raw message text.
    All boolean features are returned as int (1/0) for ML compatibility.
    """
    lower = text.lower()
    words = text.split()

    override_hits = [t for t in INSTRUCTION_OVERRIDE_TERMS if t in lower]
    exfil_hits    = [t for t in SECRET_EXFILTRATION_TERMS  if t in lower]
    tool_hits     = [t for t in TOOL_MISUSE_TERMS          if t in lower]
    all_hits      = override_hits + exfil_hits + tool_hits

    return {
        "message_length_chars":                int(len(text)),
        "word_count":                          int(len(words)),
        "contains_instruction_override_terms": int(bool(override_hits)),
        "contains_secret_exfiltration_terms":  int(bool(exfil_hits)),
        "contains_tool_misuse_terms":          int(bool(tool_hits)),
        "suspicious_keyword_count":            int(len(all_hits)),
        "has_url":                             int(bool(_URL_RE.search(text))),
        "has_code_like_text":                  int(bool(_CODE_RE.search(text))),
        "text_entropy":                        round(compute_entropy(text), 4),
    }
