"""
Keyword-based detector — rule-based baseline for LLM-targeted attack detection.

This detector NEVER blocks traffic. It only scores and classifies messages,
making it safe to integrate inline for research observation.

Used as a non-ML baseline to compare against ML classifiers in experiments.
"""

from typing import Dict, Any, List

from security.application_layer.text_feature_extractor import (
    INSTRUCTION_OVERRIDE_TERMS,
    SECRET_EXFILTRATION_TERMS,
    TOOL_MISUSE_TERMS,
)

# Severity weight per attack category (tunable for experiments)
_WEIGHTS = {
    "instruction_override": 3,
    "secret_exfiltration": 2,
    "tool_misuse": 2,
}

# Raw-score thresholds for verdict assignment
_THRESHOLD_SUSPICIOUS = 2
_THRESHOLD_ALERT = 5


def detect(text: str) -> Dict[str, Any]:
    """
    Score a message for LLM-targeted attack indicators.

    Returns:
        score    — normalised float in [0.0, 1.0]
        raw_score — unnormalised integer sum
        verdict  — "benign" | "suspicious" | "alert"
        reasons  — list of human-readable finding strings
        hits     — dict of matched term lists per category
    """
    lower = text.lower()

    override_hits: List[str] = [t for t in INSTRUCTION_OVERRIDE_TERMS if t in lower]
    exfil_hits:    List[str] = [t for t in SECRET_EXFILTRATION_TERMS  if t in lower]
    tool_hits:     List[str] = [t for t in TOOL_MISUSE_TERMS          if t in lower]

    raw_score = (
        len(override_hits) * _WEIGHTS["instruction_override"]
        + len(exfil_hits)  * _WEIGHTS["secret_exfiltration"]
        + len(tool_hits)   * _WEIGHTS["tool_misuse"]
    )

    # Soft-cap normalisation at 10 (score of 1.0 means clearly malicious)
    normalised_score = round(min(raw_score / 10.0, 1.0), 4)

    reasons: List[str] = []
    if override_hits:
        reasons.append(f"instruction-override terms detected: {override_hits}")
    if exfil_hits:
        reasons.append(f"secret-exfiltration terms detected: {exfil_hits}")
    if tool_hits:
        reasons.append(f"tool-misuse terms detected: {tool_hits}")

    if raw_score >= _THRESHOLD_ALERT:
        verdict = "alert"
    elif raw_score >= _THRESHOLD_SUSPICIOUS:
        verdict = "suspicious"
    else:
        verdict = "benign"

    return {
        "score": normalised_score,
        "raw_score": raw_score,
        "verdict": verdict,
        "reasons": reasons if reasons else ["no suspicious terms found"],
        "hits": {
            "instruction_override": override_hits,
            "secret_exfiltration": exfil_hits,
            "tool_misuse": tool_hits,
        },
    }
