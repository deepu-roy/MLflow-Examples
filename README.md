# MLFlow Observability Example

A comprehensive example demonstrating how to use MLFlow for observability and automatic tracing when working with OpenAI-compatible APIs, including local Ollama instances.

## Features

- 🔍 **Automatic Tracing**: MLFlow automatically traces OpenAI API calls
- 🦙 **Ollama Integration**: Works seamlessly with local Ollama instances  
- 📊 **Observability**: Track model performance, inputs, outputs, and metadata
- 🏗️ **Modular Design**: Clean, extensible codebase structure
- ⚙️ **Configurable**: Environment-based configuration support

## Project Structure

```
ml-flow-example/
├── src/
│   ├── __init__.py
│   ├── observability_client.py    # MLFlow observability client
│   ├── chat_client.py             # Basic chat client (no tracing)
│   └── examples.py                # All example functions
├── config/
│   ├── __init__.py
│   └── settings.py                # Configuration management  
├── examples/
│   └── simple_tracing.py          # Standalone tracing demo
├── main.py                        # Main entry point with CLI options
├── pyproject.toml                 # Project dependencies
└── README.md                      # This file
```

## Prerequisites

1. **Python 3.12+** with `uv` package manager
2. **Ollama** installed and running locally
3. **MLFlow** (installed via dependencies)

## Setup

1. **Install Ollama** (if not already installed):
   ```bash
   # macOS
   brew install ollama
   
   # Or download from https://ollama.ai
   ```

2. **Start Ollama** and pull a model:
   ```bash
   ollama serve
   ollama pull llama3  # or your preferred model
   ```

3. **Install dependencies** (already done if you followed the setup):
   ```bash
   uv add openai mlflow
   ```

## Usage

### Quick Start

```bash
# Run the main example
uv run python main.py
```

### Running the Original Simple Example

```bash
# Run all examples
uv run python main.py

# Run specific examples
uv run python main.py --basic                # Basic examples
uv run python main.py --model-comparison     # Model comparison
uv run python main.py --conversation         # Conversation tracking  
uv run python main.py --parameter-tuning     # Parameter tuning
uv run python main.py --timeline             # Timeline tracing
uv run python main.py --advanced-tracing     # Advanced timeline demo

# See all options
uv run python main.py --help
```

### Using the MLFlow UI

1. **Start MLFlow UI** (optional but recommended):
   ```bash
   uv run mlflow ui
   ```
   
2. **Open your browser** to `http://localhost:5000` to view traces and experiments

### Environment Configuration

You can customize the configuration using environment variables:

```bash
# Ollama settings
export OLLAMA_BASE_URL="http://localhost:11434/v1"
export OLLAMA_MODEL="llama3"

# MLFlow settings  
export MLFLOW_TRACKING_URI="http://localhost:5000"
export MLFLOW_EXPERIMENT_NAME="my-experiment"

# Then run
uv run python main.py
```

## Code Examples

### Basic Usage

```python
from src.observability_client import MLFlowObservabilityClient

# Initialize client with automatic tracing
client = MLFlowObservabilityClient()

# Simple query with automatic tracing
response = client.simple_query(
    model="llama3",
    prompt="Explain quantum computing"
)

print(response.choices[0].message.content)
```

### Multi-turn Conversation

```python
conversation = [
    {"role": "user", "content": "What is machine learning?"},
    {"role": "assistant", "content": "Machine learning is..."},
    {"role": "user", "content": "Give me an example"}
]

response = client.chat_completion(
    model="llama3",
    messages=conversation
)
```

## What Gets Traced

MLFlow automatically captures:

- 📝 **Input prompts and messages**
- 🤖 **Model responses and completions** 
- ⚡ **Performance metrics** (latency, token usage)
- 🔧 **Model parameters** (temperature, max_tokens, etc.)
- 📊 **Metadata** (timestamps, model versions)
- 🔗 **Conversation chains** and multi-turn dialogs

## Troubleshooting

### Common Issues

1. **Connection Error**: Make sure Ollama is running (`ollama serve`)
2. **Model Not Found**: Check available models (`ollama list`)
3. **Import Errors**: Ensure virtual environment is activated
4. **MLFlow UI**: Access at `http://localhost:5000` after running `mlflow ui`

### Checking Ollama Status

```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# List available models
ollama list

# Pull a new model
ollama pull llama3
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is open source and available under the MIT License.

## Resources

- [MLFlow Documentation](https://mlflow.org/docs/latest/index.html)
- [Ollama Documentation](https://github.com/ollama/ollama)
- [OpenAI API Documentation](https://platform.openai.com/docs/api-reference)
