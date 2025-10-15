#!/usr/bin/env python3
"""
Test script to demonstrate all separate examples
"""

from src.examples import (
    simple_query_example,
    multi_turn_conversation_example,
    model_comparison_example,
    conversation_tracking_example,
    parameter_tuning_example,
    observability_metrics_example,
    basic_examples,
    advanced_examples,
    run_all_examples,
)


def test_individual_examples():
    """Test each example individually."""
    print("🧪 Testing Individual Examples")
    print("=" * 60)

    print("1️⃣  Simple Query Example")
    print("-" * 30)
    simple_query_example()

    print("2️⃣  Multi-turn Conversation Example")
    print("-" * 30)
    multi_turn_conversation_example()

    print("3️⃣  Model Comparison Example")
    print("-" * 30)
    model_comparison_example()

    print("4️⃣  Conversation Tracking Example")
    print("-" * 30)
    conversation_tracking_example()

    print("5️⃣  Parameter Tuning Example")
    print("-" * 30)
    parameter_tuning_example()

    print("6️⃣  Custom Observability Metrics Example")
    print("-" * 30)
    observability_metrics_example()


def test_grouped_examples():
    """Test grouped examples."""
    print("\n🧪 Testing Grouped Examples")
    print("=" * 60)

    print("🔵 Basic Examples Group")
    basic_examples()

    print("🟠 Advanced Examples Group")
    advanced_examples()


def main():
    """Main test function."""
    print("🚀 Comprehensive Examples Test")
    print("=" * 80)

    choice = input("""
Choose test mode:
1. Individual examples (test each separately)
2. Grouped examples (basic + advanced groups)
3. All examples (run_all_examples function)
4. All of the above

Enter choice (1-4): """).strip()

    if choice == "1":
        test_individual_examples()
    elif choice == "2":
        test_grouped_examples()
    elif choice == "3":
        print("\n🔵 Running All Examples")
        print("=" * 60)
        run_all_examples()
    elif choice == "4":
        test_individual_examples()
        test_grouped_examples()
        print("\n🔵 Running All Examples Function")
        print("=" * 60)
        run_all_examples()
    else:
        print("Invalid choice. Running all tests...")
        test_individual_examples()
        test_grouped_examples()
        run_all_examples()

    print("\n🎉 Testing completed!")


if __name__ == "__main__":
    main()
