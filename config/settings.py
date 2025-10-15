"""Configuration settings for the ML Flow Example project."""

import os
from dataclasses import dataclass


@dataclass
class OllamaConfig:
    """Configuration for Ollama API settings."""

    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"  # Ollama ignores this but OpenAI package requires it
    default_model: str = "llama3.1:8b"


@dataclass
class MLFlowConfig:
    """Configuration for MLFlow settings."""

    tracking_uri: str = "http://localhost:5000"  # Default MLFlow tracking server
    experiment_name: str = "ollama-observability"
    enable_autolog: bool = True


@dataclass
class AppConfig:
    """Main application configuration."""

    ollama: OllamaConfig = None
    mlflow: MLFlowConfig = None

    def __post_init__(self):
        if self.ollama is None:
            self.ollama = OllamaConfig()
        if self.mlflow is None:
            self.mlflow = MLFlowConfig()


def load_config() -> AppConfig:
    """Load configuration from environment variables or use defaults."""
    config = AppConfig()

    # Override with environment variables if they exist
    config.ollama.base_url = os.getenv("OLLAMA_BASE_URL", config.ollama.base_url)
    config.ollama.default_model = os.getenv("OLLAMA_MODEL", config.ollama.default_model)
    config.mlflow.tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI", config.mlflow.tracking_uri
    )
    config.mlflow.experiment_name = os.getenv(
        "MLFLOW_EXPERIMENT_NAME", config.mlflow.experiment_name
    )

    return config
