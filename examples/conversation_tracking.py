#!/usr/bin/env python3
"""Conversation tracking example - track multi-turn conversations with MLFlow."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.examples import conversation_tracking_example

if __name__ == "__main__":
    print("💬 Conversation Tracking Example")
    print("=" * 50)
    print("This example demonstrates tracking multi-turn conversations with MLFlow.")
    print(
        "Metrics are logged for each conversation turn and the full conversation is saved."
    )
    print()

    conversation_tracking_example()

    print("✅ Conversation tracking completed!")
    print("💡 Check MLFlow UI at http://localhost:5000 to view conversation metrics")
