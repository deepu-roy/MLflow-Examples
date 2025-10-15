#!/usr/bin/env python3
"""Parameter tuning example - test different model parameters with MLFlow tracking."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.examples import parameter_tuning_example

if __name__ == "__main__":
    print("🎛️  Parameter Tuning Example")
    print("=" * 50)
    print(
        "This example tests different parameter combinations (temperature, max_tokens)"
    )
    print("and tracks the results including creativity scores using MLFlow.")
    print()

    parameter_tuning_example()

    print("✅ Parameter tuning completed!")
    print("💡 Check MLFlow UI at http://localhost:5000 to compare parameter effects")
