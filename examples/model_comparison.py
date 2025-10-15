#!/usr/bin/env python3
"""Model comparison example - compare different models on the same task."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.examples import model_comparison_example

if __name__ == "__main__":
    print("🔍 Model Comparison Example")
    print("=" * 50)
    print(
        "This example compares different models on the same task using MLFlow tracking."
    )
    print("Note: Make sure you have the models available in Ollama first.")
    print()

    model_comparison_example()

    print("✅ Model comparison completed!")
    print("💡 Check MLFlow UI at http://localhost:5000 to view results")
