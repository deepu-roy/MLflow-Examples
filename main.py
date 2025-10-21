from src.examples import (
    run_all_examples,
    advanced_tracing_example,
    basic_examples,
    model_comparison_example,
    conversation_tracking_example,
    parameter_tuning_example,
    timeline_tracing_example,
)
import sys


def print_help():
    """Print available command line options."""
    print("Available options:")
    print("  python main.py                    # Run all examples")
    print("  python main.py --basic            # Run basic examples only")
    print("  python main.py --model-comparison # Run model comparison example")
    print("  python main.py --conversation     # Run conversation tracking example")
    print("  python main.py --parameter-tuning # Run parameter tuning example")
    print("  python main.py --timeline         # Run timeline tracing example")
    print("  python main.py --advanced-tracing # Run advanced timeline tracing demo")
    print("  python main.py --help            # Show this help")


def print_troubleshooting_tips():
    """Print troubleshooting tips for common issues."""
    print("\nTroubleshooting tips:")
    print("- Make sure Ollama is running: `ollama serve`")
    print("- Check if your model exists: `ollama list`")
    print("- Verify the model name matches your available models")


def main():
    print("🚀 MLFlow Observability Example")
    print("=" * 50)
    print("Starting MLFlow tracing example with OpenAI/Ollama...")
    print("Make sure you have:")
    print("1. Ollama running locally (ollama serve)")
    print("2. A model like 'llama3.1:8b' available (ollama pull llama3.1:8b)")
    print("3. MLFlow UI running (mlflow ui) - optional")
    print("=" * 50)

    # Check for command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == "--advanced-tracing":
            print("🎯 Running Advanced Timeline Tracing Demo Only")
            print()
            try:
                advanced_tracing_example()
            except Exception as e:
                print(f"❌ Error: {e}")
                print_troubleshooting_tips()
            return
        elif sys.argv[1] == "--basic":
            print("🎯 Running Basic Examples Only")
            print()
            try:
                basic_examples()
            except Exception as e:
                print(f"❌ Error: {e}")
                print_troubleshooting_tips()
            return
        elif sys.argv[1] == "--model-comparison":
            print("🎯 Running Model Comparison Example")
            print()
            try:
                model_comparison_example()
            except Exception as e:
                print(f"❌ Error: {e}")
                print_troubleshooting_tips()
            return
        elif sys.argv[1] == "--conversation":
            print("🎯 Running Conversation Tracking Example")
            print()
            try:
                conversation_tracking_example()
            except Exception as e:
                print(f"❌ Error: {e}")
                print_troubleshooting_tips()
            return
        elif sys.argv[1] == "--parameter-tuning":
            print("🎯 Running Parameter Tuning Example")
            print()
            try:
                parameter_tuning_example()
            except Exception as e:
                print(f"❌ Error: {e}")
                print_troubleshooting_tips()
            return
        elif sys.argv[1] == "--timeline":
            print("🎯 Running Timeline Tracing Example")
            print()
            try:
                timeline_tracing_example()
            except Exception as e:
                print(f"❌ Error: {e}")
                print_troubleshooting_tips()
            return
        elif sys.argv[1] == "--help":
            print_help()
            return

    print("🔄 Running All Examples")
    print()

    try:
        run_all_examples()
    except Exception as e:
        print(f"❌ Error: {e}")
        print_troubleshooting_tips()


if __name__ == "__main__":
    main()
