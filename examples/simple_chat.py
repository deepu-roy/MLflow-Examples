#!/usr/bin/env python3
"""Simple chat examples without MLFlow observability."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.examples import simple_query_example, multi_turn_conversation_example

if __name__ == "__main__":
    print("💬 Simple Chat Examples")
    print("=" * 50)
    print(
        "These examples demonstrate basic chat functionality without MLFlow tracking."
    )
    print()

    simple_query_example()
    multi_turn_conversation_example()

    print("✅ Simple examples completed!")
    print("💡 For MLFlow tracking examples, run the observability examples")
