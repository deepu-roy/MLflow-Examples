#!/usr/bin/env python3
"""Custom observability metrics example - demonstrate custom MLFlow logging."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.examples import observability_metrics_example

if __name__ == "__main__":
    print("📊 Custom Observability Metrics Example")
    print("=" * 50)
    print("This example shows how to log custom metrics and artifacts with MLFlow.")
    print("Includes response time, creativity scores, and response artifacts.")
    print()

    observability_metrics_example()

    print("✅ Custom metrics example completed!")
    print("💡 Check MLFlow UI at http://localhost:5000 to view custom metrics")
