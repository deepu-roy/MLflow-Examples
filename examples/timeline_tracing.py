#!/usr/bin/env python3
"""
Timeline tracing example - demonstrates complex workflow with detailed MLFlow tracing.

This example shows a multi-step AI workflow with nested runs and detailed timeline
tracing that will be visible in the MLFlow UI trace view.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.examples import timeline_tracing_example

if __name__ == "__main__":
    print("🕒 Timeline Tracing Example")
    print("=" * 50)
    print(
        "This example demonstrates a complex AI workflow with detailed timeline tracing."
    )
    print(
        "It includes multiple nested steps that will show up clearly in the MLFlow UI."
    )
    print("The workflow simulates:")
    print("  1. Initial analysis")
    print("  2. Research question generation")
    print("  3. Parallel research processing")
    print("  4. Final synthesis and reporting")
    print()
    print(
        "Each step is tracked with detailed metrics, parameters, and timing information."
    )
    print()

    timeline_tracing_example()

    print("✅ Timeline tracing example completed!")
    print()
    print("🎯 To view the detailed timeline trace:")
    print("   1. Open MLFlow UI at http://localhost:5000")
    print("   2. Go to the 'timeline-tracing-demo' experiment")
    print("   3. Click on the 'complex_ai_workflow' run")
    print("   4. Switch to the 'Trace' tab to see the timeline view")
    print("   5. Expand the nested runs to see the execution flow")
    print()
    print("💡 The timeline will show the hierarchical execution with:")
    print("   - Step durations and timing")
    print("   - Nested operations and dependencies")
    print("   - Parameters and metrics for each step")
    print("   - Artifacts and text outputs")
