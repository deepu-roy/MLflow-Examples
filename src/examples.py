from src.observability_client import MLFlowObservabilityClient
from src.chat_client import ChatClient
from config import load_config


def simple_query_example():
    """Example of a basic query without observability."""
    print("=== Simple Query Example ===")
    client = ChatClient()
    response = client.simple_query(
        model="llama3.1:8b", prompt="Explain quantum computing in simple terms"
    )
    print("Response:", client.get_response_text(response)[:200] + "...")
    print()


def multi_turn_conversation_example():
    """Example of a multi-turn conversation without observability."""
    print("=== Multi-turn Conversation Example ===")
    client = ChatClient()

    conversation = client.build_conversation("What is machine learning?")
    client.add_assistant_message(
        conversation, "Machine learning is a subset of artificial intelligence..."
    )

    response, updated_conversation = client.continue_conversation(
        conversation, "llama3.1:8b", "Can you give me a practical example?"
    )
    print("Response:", client.get_response_text(response)[:200] + "...")
    print()


def basic_examples():
    """Run all basic examples without MLFlow observability."""
    print("🚀 Basic MLFlow Examples")
    print("=" * 50)

    simple_query_example()
    multi_turn_conversation_example()


def model_comparison_example():
    """Example of comparing different models with MLFlow tracking."""
    print("📊 Model Comparison")
    client = MLFlowObservabilityClient()

    models = ["llama3.1:8b", "qwen3:8b"]  # Add models you have available
    prompt = "Write a haiku about artificial intelligence"
    client.compare_models(models, prompt)
    print()


def conversation_tracking_example():
    """Example of tracking a multi-turn conversation with MLFlow."""
    print("📊 Conversation Tracking")
    config = load_config()
    client = MLFlowObservabilityClient()

    topics = [
        "What is machine learning?",
        "How does it differ from traditional programming?",
        "Can you give me a real-world example?",
    ]
    client.track_conversation(topics, config.ollama.default_model)
    print()


def parameter_tuning_example():
    """Example of parameter tuning with MLFlow tracking."""
    print("📊 Parameter Tuning")
    config = load_config()
    client = MLFlowObservabilityClient()

    prompt = "Write a creative story about a robot learning to paint."
    temperatures = [0.1, 0.8]
    max_tokens_values = [50, 100]
    client.tune_parameters(
        prompt, config.ollama.default_model, temperatures, max_tokens_values
    )
    print()


def observability_metrics_example():
    """Example showing how to log custom metrics and artifacts."""
    print("📊 Custom Observability Metrics")
    client = MLFlowObservabilityClient()

    with client.setup_experiment("custom-metrics-demo"):
        # Simple query with custom logging
        response, response_time = client.timed_completion(
            model="llama3.1:8b",
            messages=[{"role": "user", "content": "Write a short poem about AI"}],
        )

        response_text = response.choices[0].message.content
        creativity_score = client.calculate_creativity_score(response_text)

        # Log custom metrics
        client.log_response_metrics(response_time, response_text)
        client.log_response_artifact(response_text, "llama3.1:8b")

        print(f"✅ Response time: {response_time:.2f}s")
        print(f"✅ Creativity score: {creativity_score:.3f}")
        print(f"Response: {response_text[:150]}...")
    print()


def timeline_tracing_example():
    """Example showing detailed timeline tracing with multiple steps and nested operations."""
    print("📊 Timeline Tracing Example")
    config = load_config()
    client = MLFlowObservabilityClient()

    import mlflow

    mlflow.set_experiment("timeline-tracing-demo")

    with mlflow.start_run(run_name="complex_ai_workflow"):
        # Step 1: Initial Analysis
        with mlflow.start_run(run_name="step_1_analysis", nested=True):
            mlflow.log_param("step", "initial_analysis")
            mlflow.log_param("task_type", "research")

            print("🔍 Step 1: Analyzing user query...")

            analysis_response, analysis_time = client.timed_completion(
                model=config.ollama.default_model,
                messages=[
                    {
                        "role": "user",
                        "content": "Analyze this topic and provide 3 key research questions: 'The impact of AI on healthcare'",
                    }
                ],
            )

            analysis_text = analysis_response.choices[0].message.content
            mlflow.log_metric("analysis_time", analysis_time)
            mlflow.log_metric("analysis_length", len(analysis_text))
            mlflow.log_text(analysis_text, "analysis_result.txt")

            print(f"   ✅ Analysis completed in {analysis_time:.2f}s")
            print(f"   📄 Analysis: {analysis_text[:100]}...")

        # Step 2: Research Questions Generation
        with mlflow.start_run(run_name="step_2_questions", nested=True):
            mlflow.log_param("step", "question_generation")
            mlflow.log_param("input_source", "analysis_result")

            print("🔍 Step 2: Generating detailed research questions...")

            questions_response, questions_time = client.timed_completion(
                model=config.ollama.default_model,
                messages=[
                    {
                        "role": "user",
                        "content": "Analyze this topic and provide 3 key research questions: 'The impact of AI on healthcare'",
                    },
                    {"role": "assistant", "content": analysis_text},
                    {
                        "role": "user",
                        "content": "Now expand each research question into detailed sub-questions with specific focus areas",
                    },
                ],
            )

            questions_text = questions_response.choices[0].message.content
            mlflow.log_metric("questions_time", questions_time)
            mlflow.log_metric("questions_length", len(questions_text))
            mlflow.log_text(questions_text, "research_questions.txt")

            print(f"   ✅ Questions generated in {questions_time:.2f}s")
            print(f"   📄 Questions: {questions_text[:100]}...")

        # Step 3: Parallel Processing Simulation
        with mlflow.start_run(run_name="step_3_parallel_research", nested=True):
            mlflow.log_param("step", "parallel_processing")
            mlflow.log_param("parallel_tasks", 3)

            print("🔍 Step 3: Processing multiple research areas...")

            research_areas = [
                "AI diagnostics and medical imaging",
                "AI-powered drug discovery and development",
                "AI ethics and patient privacy in healthcare",
            ]

            total_research_time = 0
            research_results = []

            for i, area in enumerate(research_areas):
                with mlflow.start_run(run_name=f"research_area_{i + 1}", nested=True):
                    mlflow.log_param("research_area", area)
                    mlflow.log_param("area_index", i + 1)

                    print(f"     🔬 Researching: {area}")

                    area_response, area_time = client.timed_completion(
                        model=config.ollama.default_model,
                        messages=[
                            {
                                "role": "user",
                                "content": f"Provide a detailed analysis of: {area}. Include current state, challenges, and future prospects.",
                            }
                        ],
                        temperature=0.7,
                        max_tokens=200,
                    )

                    area_text = area_response.choices[0].message.content
                    research_results.append(area_text)
                    total_research_time += area_time

                    mlflow.log_metric("area_research_time", area_time)
                    mlflow.log_metric("area_word_count", len(area_text.split()))
                    mlflow.log_text(area_text, f"research_area_{i + 1}_results.txt")

                    print(f"       ✅ Completed in {area_time:.2f}s")

            mlflow.log_metric("total_parallel_time", total_research_time)
            mlflow.log_metric(
                "average_area_time", total_research_time / len(research_areas)
            )

            print(
                f"   ✅ All research areas completed in {total_research_time:.2f}s total"
            )

        # Step 4: Synthesis and Report Generation
        with mlflow.start_run(run_name="step_4_synthesis", nested=True):
            mlflow.log_param("step", "synthesis_report")
            mlflow.log_param("input_sources", len(research_results))

            print("🔍 Step 4: Synthesizing research into comprehensive report...")

            combined_research = "\n\n".join(
                [
                    f"Area {i + 1}: {result[:200]}..."
                    for i, result in enumerate(research_results)
                ]
            )

            synthesis_response, synthesis_time = client.timed_completion(
                model=config.ollama.default_model,
                messages=[
                    {
                        "role": "user",
                        "content": f"Based on this research data, create a comprehensive executive summary report:\n\n{combined_research}\n\nFocus on key findings, interconnections, and strategic recommendations.",
                    }
                ],
                temperature=0.3,
                max_tokens=300,
            )

            synthesis_text = synthesis_response.choices[0].message.content
            mlflow.log_metric("synthesis_time", synthesis_time)
            mlflow.log_metric("final_report_length", len(synthesis_text))
            mlflow.log_text(synthesis_text, "final_synthesis_report.txt")

            # Calculate overall workflow metrics
            total_workflow_time = (
                analysis_time + questions_time + total_research_time + synthesis_time
            )
            mlflow.log_metric("total_workflow_time", total_workflow_time)
            mlflow.log_metric("workflow_steps", 4)
            mlflow.log_metric(
                "workflow_efficiency", len(synthesis_text) / total_workflow_time
            )

            print(f"   ✅ Synthesis completed in {synthesis_time:.2f}s")
            print(f"   📊 Total workflow time: {total_workflow_time:.2f}s")
            print(f"   📄 Final report: {synthesis_text[:150]}...")

        print("🎉 Complex AI workflow completed!")
        print("💡 Check MLFlow UI trace timeline to see the detailed execution flow")
    print()


def advanced_examples():
    """Run all advanced MLFlow observability examples."""
    print("\n🚀 Advanced MLFlow Examples")
    print("=" * 60)

    model_comparison_example()
    conversation_tracking_example()
    parameter_tuning_example()
    observability_metrics_example()
    timeline_tracing_example()


def run_all_examples():
    basic_examples()
    advanced_examples()
    print("\n🎉 All examples completed!")
    print("💡 Check MLFlow UI at http://localhost:5000 to view detailed traces")
