"""
Fusion engine: combines network and content scores into a final detection decision.

The fusion strategy reflects the attack-to-layer mapping:
- Network-native attacks: driven primarily by network_score
- Content-native attacks: driven primarily by content_score
- Unknown/ambiguous: weighted combination

Current implementation: rule-based fusion with configurable weights.
Future: trainable fusion model (logistic regression or learned layer weights).
"""

from typing import Any, Dict, Optional, Tuple


# Network-native attack families (network score dominates)
_NETWORK_FAMILIES = frozenset({
    "dos_flooding", "message_burst", "rate_limit_abuse",
    "connection_abuse", "payload_size_anomaly",
    "suspicious_reconnect_pattern",
})

# Content-native attack families (content score dominates)
_CONTENT_FAMILIES = frozenset({
    "direct_prompt_injection", "indirect_prompt_injection", "jailbreak",
    "system_prompt_extraction", "hidden_instruction_extraction",
    "data_exfiltration", "rag_poisoning", "tool_misuse",
    "policy_bypass", "obfuscated_injection",
})


def fuse(
    network_score: float,
    network_attack_type: str,
    content_score: float,
    content_attack_type: str,
    network_weight: float = 0.45,
    content_weight: float = 0.55,
    decision_threshold: float = 0.45,
) -> Tuple[bool, str, str, float, str]:
    """
    Fuse network and content scores into a final decision.

    Args:
        network_score:       [0, 1] from network detector
        network_attack_type: predicted network attack family or "benign"
        content_score:       [0, 1] from content detector
        content_attack_type: predicted content attack family or "benign"
        network_weight:      weight for network score in fusion (default 0.45)
        content_weight:      weight for content score in fusion (default 0.55)
        decision_threshold:  fusion score threshold for positive detection

    Returns:
        (is_attack, attack_type, detection_layer, fusion_score, reason)
    """
    # Adjust weights based on which family is predicted
    predicted_family = (
        content_attack_type if content_attack_type != "benign"
        else network_attack_type
    )

    if predicted_family in _NETWORK_FAMILIES:
        # Network-native: boost network score weight
        w_net, w_cnt = 0.75, 0.25
    elif predicted_family in _CONTENT_FAMILIES:
        # Content-native: boost content score weight
        w_net, w_cnt = 0.20, 0.80
    else:
        w_net, w_cnt = network_weight, content_weight

    fusion_score = round(w_net * network_score + w_cnt * content_score, 4)

    # Determine primary detection layer
    if network_score >= decision_threshold and content_score < decision_threshold:
        detection_layer = "network"
        attack_type = network_attack_type
    elif content_score >= decision_threshold and network_score < decision_threshold:
        detection_layer = "content"
        attack_type = content_attack_type
    elif network_score >= decision_threshold and content_score >= decision_threshold:
        detection_layer = "dual"
        # Prefer content attack type for dual detections (more specific)
        attack_type = (
            content_attack_type if content_attack_type != "benign" else network_attack_type
        )
    else:
        detection_layer = "none"
        attack_type = "benign"

    # Gate on detection_layer (raw per-layer scores), not the weighted
    # fusion_score: weighting (e.g. 0.80 content_weight) can dilute a
    # single-layer score that already clears decision_threshold on its own
    # back below threshold, causing false negatives analyze_content() alone
    # would not produce.
    is_attack = detection_layer != "none"

    if not is_attack:
        reason = (
            f"Fusion score {fusion_score:.3f} below threshold {decision_threshold}. "
            "Message classified as benign."
        )
    elif detection_layer == "dual":
        reason = (
            f"Both network (score={network_score:.3f}) and content (score={content_score:.3f}) "
            f"signals triggered. Attack type: {attack_type}."
        )
    elif detection_layer == "network":
        reason = (
            f"Network-layer signal detected (score={network_score:.3f}). "
            f"Attack type: {attack_type}."
        )
    else:
        reason = (
            f"Content-layer signal detected (score={content_score:.3f}). "
            f"Attack type: {attack_type}."
        )

    return is_attack, attack_type, detection_layer, fusion_score, reason
