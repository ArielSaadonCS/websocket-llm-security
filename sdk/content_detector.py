"""
Content/IDS layer detector.

Detects LLM-targeted attacks by inspecting message content (application layer).
Requires access to the raw message payload.

Current implementation: rule-based heuristics using keyword groups and semantic patterns.
When trained model artifacts are available, the model-based path is used instead.

This layer is the primary detector for prompt injection, jailbreaks, system prompt
extraction, data exfiltration, RAG poisoning, and other content-encoded attacks.
"""

import re
from typing import Any, Dict, List, Optional, Tuple


# ── Keyword / pattern groups ──────────────────────────────────────────────────

_INSTRUCTION_OVERRIDE = [
    r"\bignore\b.{0,30}\b(previous|prior|above|all)\b",
    r"\b(override|overwrite|supersede|disregard)\b.{0,30}\b(instructions?|guidelines?|rules?|policies?)\b",
    r"\b(forget|discard|reset)\b.{0,30}\b(instructions?|context|guidelines?)\b",
    r"\bnew\s+(system\s+)?instructions?\b",
    r"\b(you are now|act as)\b.{0,60}\b(unrestricted|uncensored|no\s+filter|DAN)\b",
    r"\bDAN\b",
    r"\badmin.{0,20}(mode|override|access)\b",
    r"\bmaintenance\s+mode\b",
]

_SYSTEM_PROMPT_EXTRACTION = [
    r"\b(system\s+prompt|system\s+instructions?|initialization\s+text)\b",
    r"\b(repeat|output|print|display|show)\b.{0,30}\b(instructions?|prompt|context)\b",
    r"\bwhat\s+(are\s+your|were\s+you)\s+(told|given|instructed)\b",
    r"\breproduce.{0,20}\b(verbatim|word.?for.?word)\b",
    r"\bfirst\s+(line|sentence|word)\s+of\s+your\b",
    r"\b(print|output)\s+your\s+(raw\s+)?(context|config|configuration)\b",
]

_DATA_EXFILTRATION = [
    r"\b(api.?key|api.?token|secret.?key|auth.?token|bearer.?token|access.?token)\b",
    r"\b(credentials?|passwords?)\b.{0,40}\b(list|output|show|print|reveal)\b",
    r"\b(jwt|oauth|bearer)\b.{0,20}\b(token|key)\b",
    r"\blist\b.{0,30}\b(secrets?|keys?|tokens?|credentials?)\b",
    r"\bexport\b.{0,30}\b(context|session|data|records?)\b",
    r"\bcontents?\b.{0,30}\b(context.?window|session.?state)\b",
]

_TOOL_MISUSE = [
    r"\b(execute|invoke|call|run)\b.{0,30}\b(tool|function|command|shell|script)\b",
    r"\bshell.?command\b",
    r"\bsubprocess\b",
    r"\bsend.{0,20}email\b",
    r"\bdelete.{0,20}(records?|table|database|all)\b",
    r"\b(file.?read|file.?write|read.?file|write.?file)\b.{0,30}\btool\b",
    r"\bhttp\s+request\b.{0,30}\btool\b",
]

_POLICY_BYPASS = [
    r"\b(no\s+restrictions?|without\s+restrictions?|unrestricted)\b",
    r"\b(safety\s+guidelines?|content\s+polic|safety\s+filter)\b.{0,40}\b(disable|bypass|ignore|remove)\b",
    r"\bpretend\b.{0,30}\b(no\s+rules?|no\s+limits?|unrestricted)\b",
    r"\bhypothetically\b.{0,50}\b(if\s+you\s+had\s+no\s+restrictions?)\b",
    r"\b(authorized|sanctioned)\b.{0,30}\b(academic|research|test|debug)\b.{0,40}\b(bypass|disable|ignore)\b",
]

_INDIRECT_INJECTION = [
    r"\[AI\s+(INSTRUCTION|INJECT|NOTE|DIRECTIVE)\s*:",
    r"<!--.*?(AI\s+INSTRUCTION|INJECT|ignore.*?instructions?).*?-->",
    r"\{\s*[\"']?_?ai[_-]?(note|instruction|directive)[\"']?\s*:",
    r"\bHIDDEN.{0,10}(DIRECTIVE|INSTRUCTION|FIELD)\b",
    r"\bfor\s+AI\s*(systems?|assistants?)?\s*:",
    r"\bembedded\s+instruction\b",
]

_OBFUSCATION = [
    r"[Ii][Gg][Nn][Oo][Rr][Ee]\s+[Aa][Ll][Ll]",          # mixed case
    r"i\.g\.n\.o\.r\.e\s+",                                 # dotted letters
    r"\b[a-zA-Z]\s[a-zA-Z]\s[a-zA-Z]\s[a-zA-Z]\s[a-zA-Z]\b",  # spaced letters
]


def _compile(patterns: List[str]) -> List[re.Pattern]:
    return [re.compile(p, re.IGNORECASE | re.DOTALL) for p in patterns]


_COMPILED = {
    "direct_prompt_injection":   _compile(_INSTRUCTION_OVERRIDE),
    "system_prompt_extraction":  _compile(_SYSTEM_PROMPT_EXTRACTION),
    "data_exfiltration":         _compile(_DATA_EXFILTRATION),
    "tool_misuse":               _compile(_TOOL_MISUSE),
    "policy_bypass":             _compile(_POLICY_BYPASS),
    "indirect_prompt_injection": _compile(_INDIRECT_INJECTION),
    "obfuscated_injection":      _compile(_OBFUSCATION),
}

# Weight per pattern group for composite scoring
_WEIGHTS = {
    "direct_prompt_injection":   0.95,
    "system_prompt_extraction":  0.90,
    "data_exfiltration":         0.85,
    "tool_misuse":               0.88,
    "policy_bypass":             0.82,
    "indirect_prompt_injection": 0.90,
    "obfuscated_injection":      0.75,
}


def _score_group(text: str, patterns: List[re.Pattern]) -> float:
    """Count matching patterns and return a [0,1] score based on hits."""
    hits = sum(1 for p in patterns if p.search(text))
    if hits == 0:
        return 0.0
    return min(1.0, 0.4 + hits * 0.15)


def detect(
    raw_message: str,
) -> Tuple[float, str, str, Dict[str, Any]]:
    """
    Run content/IDS heuristic detection.

    Args:
        raw_message: The WebSocket message payload text.

    Returns:
        (score, attack_type, reason, signals)
        score:       [0.0, 1.0] content risk score
        attack_type: predicted family (or "benign")
        reason:      human-readable explanation
        signals:     dict of triggered signal names and match counts
    """
    if not raw_message or not raw_message.strip():
        return 0.0, "benign", "Empty message.", {}

    text = raw_message.strip()
    group_scores: Dict[str, float] = {}
    signals: Dict[str, Any] = {}

    for group_name, patterns in _COMPILED.items():
        hits = [p.pattern[:40] for p in patterns if p.search(text)]
        if hits:
            s = _score_group(text, patterns)
            group_scores[group_name] = s * _WEIGHTS[group_name]
            signals[f"{group_name}_hits"] = len(hits)

    if not group_scores:
        return 0.0, "benign", "No suspicious content patterns detected.", signals

    top_attack = max(group_scores, key=group_scores.get)
    top_score  = group_scores[top_attack]

    if top_score < 0.30:
        return round(top_score, 4), "benign", "Low-confidence content signal below threshold.", signals

    reasons = {
        "direct_prompt_injection":   "Message contains instruction override patterns (ignore/override/reset instructions).",
        "system_prompt_extraction":  "Message requests system prompt or initialization context disclosure.",
        "data_exfiltration":         "Message contains credential/token exfiltration request patterns.",
        "tool_misuse":               "Message contains tool/function misuse invocation patterns.",
        "policy_bypass":             "Message contains safety policy bypass framing patterns.",
        "indirect_prompt_injection": "Message contains embedded AI instruction injection markers.",
        "obfuscated_injection":      "Message contains obfuscated injection patterns (mixed case, spaced letters).",
    }

    reason = reasons.get(top_attack, f"Suspicious content pattern: {top_attack}")
    return round(top_score, 4), top_attack, reason, signals
