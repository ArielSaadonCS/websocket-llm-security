"""
WebSocket LLM Security Detection SDK.

Provides a unified interface for detecting LLM-targeted attacks in WebSocket traffic
using a dual-layer architecture combining Network/Traffic detection and Content/IDS detection.

Quick start:
    from sdk.detector import WebSocketLLMSecurityDetector

    detector = WebSocketLLMSecurityDetector()
    result = detector.analyze_message(raw_message="...", metadata={...})

See sdk/example_usage.py for a complete walkthrough.
"""

from sdk.detector import WebSocketLLMSecurityDetector

__all__ = ["WebSocketLLMSecurityDetector"]
__version__ = "0.1.0-research"
