import mlflow
from openai import OpenAI
from typing import Dict, List
import time


class MLFlowObservabilityClient:
    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
        enable_autolog: bool = True,
    ):
        self.base_url = base_url
        self.api_key = api_key

        if enable_autolog:
            self._setup_autolog()

        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
        )

    def _setup_autolog(self):
        mlflow.openai.autolog()
        mlflow.langchain.autolog()
        mlflow.llama_index.autolog()
        mlflow.dspy.autolog()

    def setup_experiment(self, experiment_name: str):
        mlflow.set_experiment(experiment_name)
        return mlflow.start_run()

    def log_response_metrics(self, response_time: float, response_text: str):
        mlflow.log_metric("response_time_seconds", response_time)
        mlflow.log_metric("response_length", len(response_text))
        mlflow.log_metric("word_count", len(response_text.split()))

    def log_conversation_artifact(
        self,
        conversation_history: List[Dict[str, str]],
        filename: str = "conversation.txt",
    ):
        conversation_text = "\n\n".join(
            [
                f"{'User' if msg['role'] == 'user' else 'Assistant'}: {msg['content']}"
                for msg in conversation_history
            ]
        )
        with open(filename, "w") as f:
            f.write(conversation_text)
        mlflow.log_artifact(filename)

    def log_response_artifact(self, response_text: str, model: str):
        filename = f"response_{model.replace(':', '_')}.txt"
        with open(filename, "w") as f:
            f.write(response_text)
        mlflow.log_artifact(filename)

    def calculate_creativity_score(self, text: str) -> float:
        unique_words = len(set(text.lower().split()))
        total_words = len(text.split())
        return unique_words / total_words if total_words > 0 else 0

    def timed_completion(self, model: str, messages: List[Dict[str, str]], **kwargs):
        start_time = time.time()
        response = self.client.chat.completions.create(
            model=model, messages=messages, **kwargs
        )
        end_time = time.time()
        return response, end_time - start_time

    def compare_models(
        self, models: List[str], prompt: str, experiment_name: str = "model-comparison"
    ):
        mlflow.set_experiment(experiment_name)
        for model in models:
            with mlflow.start_run(run_name=f"model_{model.replace(':', '_')}"):
                try:
                    print(f"Testing model: {model}")

                    mlflow.log_param("model_name", model)
                    mlflow.log_param("prompt", prompt)

                    response, response_time = self.timed_completion(
                        model=model, messages=[{"role": "user", "content": prompt}]
                    )

                    response_text = response.choices[0].message.content
                    self.log_response_metrics(response_time, response_text)
                    self.log_response_artifact(response_text, model)

                    print(f"✅ {model}: {response_time:.2f}s")
                    print(f"Response: {response_text[:100]}...")
                    print("-" * 50)

                except Exception as e:
                    print(f"❌ Error with {model}: {e}")
                    mlflow.log_param("error", str(e))

    def track_conversation(
        self,
        topics: List[str],
        model: str,
        experiment_name: str = "conversation-tracking",
    ):
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=f"conversation_{len(topics)}_turns"):
            conversation_history = []
            mlflow.log_param("conversation_length", len(topics))
            mlflow.log_param("model", model)

            for i, user_input in enumerate(topics):
                print(f"Turn {i + 1}: {user_input}")
                conversation_history.append({"role": "user", "content": user_input})

                try:
                    response, response_time = self.timed_completion(
                        model=model, messages=conversation_history
                    )

                    assistant_response = response.choices[0].message.content
                    conversation_history.append(
                        {"role": "assistant", "content": assistant_response}
                    )

                    mlflow.log_metric(f"turn_{i + 1}_response_time", response_time)
                    mlflow.log_metric(
                        f"turn_{i + 1}_response_length", len(assistant_response)
                    )

                    print(f"Assistant: {assistant_response[:150]}...")
                    print("=" * 50)

                except Exception as e:
                    print(f"❌ Error on turn {i + 1}: {e}")
                    mlflow.log_param(f"turn_{i + 1}_error", str(e))

            self.log_conversation_artifact(
                conversation_history, "full_conversation.txt"
            )

    def tune_parameters(
        self,
        prompt: str,
        model: str,
        temperatures: List[float],
        max_tokens_values: List[int],
        experiment_name: str = "parameter-tuning",
    ):
        mlflow.set_experiment(experiment_name)
        for temp in temperatures:
            for max_tokens in max_tokens_values:
                with mlflow.start_run(run_name=f"temp_{temp}_tokens_{max_tokens}"):
                    try:
                        print(f"Testing temperature={temp}, max_tokens={max_tokens}")

                        mlflow.log_param("temperature", temp)
                        mlflow.log_param("max_tokens", max_tokens)
                        mlflow.log_param("model", model)
                        mlflow.log_param("prompt", prompt[:50] + "...")

                        response, response_time = self.timed_completion(
                            model=model,
                            messages=[{"role": "user", "content": prompt}],
                            temperature=temp,
                            max_tokens=max_tokens,
                        )

                        response_text = response.choices[0].message.content
                        creativity_score = self.calculate_creativity_score(
                            response_text
                        )

                        mlflow.log_metric("response_time", response_time)
                        mlflow.log_metric("actual_tokens", len(response_text.split()))
                        mlflow.log_metric("character_count", len(response_text))
                        mlflow.log_metric("creativity_score", creativity_score)

                        print(f"✅ Creativity score: {creativity_score:.3f}")
                        print("-" * 30)

                    except Exception as e:
                        print(f"❌ Error: {e}")
                        mlflow.log_param("error", str(e))
