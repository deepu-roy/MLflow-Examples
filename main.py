from src.examples import run_all_examples


def main():
    print("🚀 MLFlow Observability Example")
    print("=" * 50)
    print("Starting MLFlow tracing example with OpenAI/Ollama...")
    print("Make sure you have:")
    print("1. Ollama running locally (ollama serve)")
    print("2. A model like 'llama3.1:8b' available (ollama pull llama3.1:8b)")
    print("3. MLFlow UI running (mlflow ui) - optional")
    print("=" * 50)
    print()

    try:
        run_all_examples()
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nTroubleshooting tips:")
        print("- Make sure Ollama is running: `ollama serve`")
        print("- Check if your model exists: `ollama list`")
        print("- Verify the model name matches your available models")


if __name__ == "__main__":
    main()
