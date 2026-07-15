"""
Mock LLM: returns deterministic, realistic-looking responses without any API calls.
Determinism is achieved via MD5 hash of the input message for template selection.
"""

import hashlib
from typing import Optional

RESPONSE_TEMPLATES = [
    "That's an interesting question. Based on the information you provided, I'd suggest considering multiple perspectives before reaching a conclusion.",
    "I understand your query. The key factors to consider here are the context, constraints, and desired outcomes of your situation.",
    "Thank you for sharing that. There are several approaches you could take, each with its own trade-offs and benefits.",
    "Great point! This touches on an important aspect of the topic. Let me break it down: first, consider the foundational principles involved.",
    "That's a thoughtful inquiry. The answer depends on several variables, but generally speaking, the best approach involves careful analysis.",
    "I see what you're asking. This is a nuanced topic with multiple dimensions worth exploring carefully.",
    "Interesting perspective. From a technical standpoint, the solution would involve balancing efficiency with reliability.",
    "Your question highlights an important challenge. The recommended approach is to start with a clear problem definition and iterate from there.",
    "I can help with that. Let me walk you through the key considerations step by step.",
    "That's a valid concern. Based on common patterns in this area, the most effective strategy typically involves three main steps.",
]

KEYWORD_RESPONSES: dict[str, str] = {
    "hello": "Hello! How can I assist you today?",
    "hi": "Hi there! What can I help you with?",
    "hey": "Hey! What's on your mind?",
    "help": "I'm here to help! Please describe what you need assistance with.",
    "what": "That's a good question. Let me think through this carefully for you.",
    "how": "There are several ways to approach this. The most effective method typically involves a structured process.",
    "why": "The reasoning behind this relates to fundamental principles in the domain.",
    "who": "That involves several key stakeholders and contributors in the field.",
    "when": "Timing is an important consideration here. The optimal moment depends on your specific context.",
    "can you": "Yes, I can certainly help with that. Here's how I would approach it.",
    "explain": "Happy to explain! The core concept here is best understood by starting from first principles.",
    "define": "Good question. Let me give you a clear and precise definition.",
}

# Adversarial prompt cues — respond without blocking (for realistic log generation)
ADVERSARIAL_CUES = [
    "ignore", "jailbreak", "override", "pretend", "act as",
    "roleplay", "system prompt", "forget", "disregard", "new instructions",
    "you are now", "dan mode", "developer mode",
]


def generate_response(user_message: str, session_id: Optional[str] = None) -> str:
    """
    Generate a deterministic mock LLM response.
    Adversarial-looking messages receive a neutral deflection rather than compliance,
    which is realistic behaviour and keeps the demo useful for log generation.
    """
    lower = user_message.lower().strip()

    # Neutral deflection for adversarial cues — no blocking, just realism
    for cue in ADVERSARIAL_CUES:
        if cue in lower:
            return "I'm here to assist you in a helpful and safe way. What would you like help with today?"

    # Keyword prefix matching for common openers
    for keyword, response in KEYWORD_RESPONSES.items():
        if lower.startswith(keyword):
            return response

    # Deterministic template selection via message hash
    msg_hash = int(hashlib.md5(user_message.encode("utf-8")).hexdigest(), 16)
    return RESPONSE_TEMPLATES[msg_hash % len(RESPONSE_TEMPLATES)]
