"""
Convenience launcher for the WebSocket chat demo.

Usage (from project root):
    python scripts/run_demo.py

Then open http://localhost:8000 in your browser.
Logs are written to data/logs/ as you chat.
"""

import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).parent.parent


def main() -> None:
    print("╔══════════════════════════════════════════════════╗")
    print("║   LLM WebSocket Security Research — Demo         ║")
    print("╚══════════════════════════════════════════════════╝")
    print()
    print("  Backend : http://localhost:8000/ws/chat")
    print("  Frontend: http://localhost:8000")
    print("  Logs    : data/logs/session_*.jsonl")
    print()
    print("  Press Ctrl+C to stop.")
    print()

    subprocess.run(
        [
            sys.executable, "-m", "uvicorn",
            "app.main:app",
            "--host", "0.0.0.0",
            "--port", "8000",
            "--reload",
        ],
        cwd=str(_ROOT),
    )


if __name__ == "__main__":
    main()
