from src.observability_client import MLFlowObservabilityClient
from src.chat_client import ChatClient
from config import load_config
import mlflow
import time
from concurrent.futures import ThreadPoolExecutor
import threading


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
    import mlflow.tracing

    mlflow.set_experiment("timeline-tracing-demo")

    # Enable tracing
    mlflow.tracing.enable()

    # Use simple tracing approach without parameter conflicts
    with mlflow.start_run(run_name="complex_ai_workflow_with_traces"):
        print("🔍 Step 1: Analyzing user query...")

        # Create trace for step 1
        with mlflow.start_span(name="step_1_analysis") as span1:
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

            # Log to span
            span1.set_inputs({"task": "initial_analysis", "topic": "AI on healthcare"})
            span1.set_outputs(
                {"result": analysis_text[:100] + "...", "time": analysis_time}
            )
            span1.set_attributes(
                {"step_number": 1, "model": config.ollama.default_model}
            )

            print(f"   ✅ Analysis completed in {analysis_time:.2f}s")
            print(f"   📄 Analysis: {analysis_text[:100]}...")

        print("🔍 Step 2: Generating detailed research questions...")

        # Create trace for step 2
        with mlflow.start_span(name="step_2_questions") as span2:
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

            # Log to span
            span2.set_inputs(
                {
                    "task": "question_generation",
                    "input_analysis": analysis_text[:50] + "...",
                }
            )
            span2.set_outputs(
                {"result": questions_text[:100] + "...", "time": questions_time}
            )
            span2.set_attributes(
                {"step_number": 2, "model": config.ollama.default_model}
            )

            print(f"   ✅ Questions generated in {questions_time:.2f}s")
            print(f"   📄 Questions: {questions_text[:100]}...")

        print("🔍 Step 3: Processing multiple research areas...")

        # Create trace for step 3 - parallel research
        with mlflow.start_span(name="step_3_parallel_research") as span3:
            research_areas = [
                "AI diagnostics and medical imaging",
                "AI-powered drug discovery and development",
                "AI ethics and patient privacy in healthcare",
            ]

            total_research_time = 0
            research_results = []

            span3.set_inputs({"task": "parallel_research", "areas": research_areas})

            for i, area in enumerate(research_areas):
                print(f"     🔬 Researching: {area}")

                # Create child span for each research area
                with mlflow.start_span(name=f"research_area_{i + 1}") as area_span:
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

                    # Log to area span
                    area_span.set_inputs({"research_area": area, "area_index": i + 1})
                    area_span.set_outputs(
                        {"result": area_text[:100] + "...", "time": area_time}
                    )
                    area_span.set_attributes(
                        {"word_count": len(area_text.split()), "temperature": 0.7}
                    )

                    print(f"       ✅ Completed in {area_time:.2f}s")

            # Set outputs for parent span
            span3.set_outputs(
                {
                    "total_time": total_research_time,
                    "areas_completed": len(research_areas),
                }
            )
            span3.set_attributes(
                {
                    "parallel_tasks": 3,
                    "average_time": total_research_time / len(research_areas),
                }
            )

            print(
                f"   ✅ All research areas completed in {total_research_time:.2f}s total"
            )

        print("🔍 Step 4: Synthesizing research into comprehensive report...")

        # Create trace for step 4
        with mlflow.start_span(name="step_4_synthesis") as span4:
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

            # Log to span
            span4.set_inputs(
                {"task": "synthesis", "input_sources": len(research_results)}
            )
            span4.set_outputs(
                {"result": synthesis_text[:150] + "...", "time": synthesis_time}
            )
            span4.set_attributes(
                {"report_length": len(synthesis_text), "temperature": 0.3}
            )

            print(f"   ✅ Synthesis completed in {synthesis_time:.2f}s")
            print(f"   📄 Final report: {synthesis_text[:150]}...")

        # Calculate overall workflow metrics
        total_workflow_time = (
            analysis_time + questions_time + total_research_time + synthesis_time
        )

        # Log overall metrics to the main run
        mlflow.log_param("workflow_type", "complex_ai_analysis")
        mlflow.log_metric("total_workflow_time", total_workflow_time)
        mlflow.log_metric("workflow_steps", 4)
        mlflow.log_metric(
            "workflow_efficiency", len(synthesis_text) / total_workflow_time
        )

        print(f"   📊 Total workflow time: {total_workflow_time:.2f}s")
        print("🎉 Complex AI workflow completed!")
        print("💡 Check MLFlow UI Traces tab to see the detailed execution timeline")

    print()


def advanced_tracing_example():
    """Advanced AI workflow with complex timeline patterns showing sequential and parallel processing."""
    print("🚀 Advanced Timeline Tracing")
    
    # Enable MLflow tracing
    mlflow.tracing.enable()
    
    # Set experiment
    mlflow.set_experiment("advanced-timeline-demo")
    
    print("🔄 Creating advanced MLflow traces with complex timeline...")
    
    # Initialize clients
    config = load_config()
    chat_client = ChatClient()
    
    @mlflow.trace(name="complex_ai_research_workflow")
    def complex_research_workflow():
        """Complex AI research workflow with sequential and parallel patterns."""
        
        main_topic = "AI applications in modern healthcare systems"
        
        # Phase 1: Sequential Analysis
        print("📋 Phase 1: Sequential Analysis")
        
        with mlflow.start_span(name="phase_1_topic_analysis") as phase1:
            print("   🔍 Analyzing main topic...")
            
            analysis_prompt = f"Analyze this topic and identify 3 key research areas: {main_topic}"
            response_obj = chat_client.simple_query(config.ollama.default_model, analysis_prompt)
            topic_analysis = response_obj.choices[0].message.content
            
            phase1.set_inputs({"main_topic": main_topic})
            phase1.set_outputs({"analysis_result": topic_analysis[:200] + "..."})
            phase1.set_attributes({
                "phase": "sequential_analysis",
                "processing_time": time.time(),
                "analysis_length": len(topic_analysis)
            })
            
            print(f"   ✅ Topic analysis completed ({len(topic_analysis)} chars)")
            time.sleep(0.5)  # Simulate processing delay
        
        # Phase 2: Parallel Research (Multiple simultaneous spans)
        print("📋 Phase 2: Parallel Research")
        
        research_areas = [
            "AI diagnostic imaging and radiology",
            "Machine learning in drug discovery", 
            "AI-powered patient monitoring systems"
        ]
        
        def research_single_area(area, index):
            """Research a single area with its own span."""
            with mlflow.start_span(name=f"parallel_research_area_{index}") as area_span:
                print(f"   🔬 Researching: {area}")
                
                research_prompt = f"Provide detailed research insights on: {area}"
                response_obj = chat_client.simple_query(config.ollama.default_model, research_prompt)
                research_result = response_obj.choices[0].message.content
                
                area_span.set_inputs({"research_area": area, "area_index": index})
                area_span.set_outputs({"research_insights": research_result[:150] + "..."})
                area_span.set_attributes({
                    "phase": "parallel_research",
                    "area_complexity": "high" if len(research_result) > 500 else "medium",
                    "research_depth": len(research_result.split()),
                    "thread_id": threading.current_thread().ident
                })
                
                print(f"     ✅ Area {index} research completed")
                return research_result
        
        # Execute parallel research
        with mlflow.start_span(name="phase_2_parallel_coordinator") as phase2:
            phase2.set_inputs({"research_areas": research_areas, "parallel_tasks": len(research_areas)})
            
            # Use ThreadPoolExecutor for true parallel execution
            with ThreadPoolExecutor(max_workers=3) as executor:
                futures = []
                for i, area in enumerate(research_areas, 1):
                    future = executor.submit(research_single_area, area, i)
                    futures.append(future)
                
                # Collect results
                research_results = []
                for future in futures:
                    result = future.result()
                    research_results.append(result)
            
            phase2.set_outputs({"completed_research_count": len(research_results)})
            phase2.set_attributes({
                "phase": "parallel_coordination",
                "total_research_length": sum(len(r) for r in research_results),
                "parallel_efficiency": "high"
            })
            
            print(f"   ✅ All parallel research completed ({len(research_results)} areas)")
        
        # Phase 3: Sequential Synthesis
        print("📋 Phase 3: Sequential Synthesis") 
        
        with mlflow.start_span(name="phase_3_data_consolidation") as phase3a:
            print("   📊 Consolidating research data...")
            
            # Consolidate all research
            consolidated_data = "\n\n".join([
                f"Research Area {i+1}: {result[:100]}..."
                for i, result in enumerate(research_results)
            ])
            
            phase3a.set_inputs({"research_results": len(research_results)})
            phase3a.set_outputs({"consolidated_length": len(consolidated_data)})
            phase3a.set_attributes({
                "phase": "data_consolidation",
                "consolidation_method": "sequential_aggregation",
                "data_sources": len(research_results)
            })
            
            time.sleep(0.3)  # Processing delay
        
        with mlflow.start_span(name="phase_4_final_synthesis") as phase3b:
            print("   ✨ Generating final synthesis...")
            
            synthesis_prompt = f"Create a comprehensive synthesis report based on this research: {consolidated_data[:500]}..."
            response_obj = chat_client.simple_query(config.ollama.default_model, synthesis_prompt)
            final_synthesis = response_obj.choices[0].message.content
            
            phase3b.set_inputs({"consolidated_data_length": len(consolidated_data)})
            phase3b.set_outputs({"final_report": final_synthesis[:200] + "..."})
            phase3b.set_attributes({
                "phase": "final_synthesis",
                "synthesis_complexity": "comprehensive",
                "final_word_count": len(final_synthesis.split()),
                "quality_indicators": ["comprehensive", "well_structured", "research_based"]
            })
            
            print(f"   ✅ Final synthesis completed ({len(final_synthesis)} chars)")
        
        # Phase 4: Quality Validation (Sequential but with sub-steps)
        print("📋 Phase 4: Quality Validation")
        
        with mlflow.start_span(name="phase_5_quality_validation") as phase4:
            
            # Sub-step: Content validation
            with mlflow.start_span(name="content_validation") as substep1:
                content_score = 0.85 if len(final_synthesis) > 1000 else 0.7
                substep1.set_attributes({"validation_type": "content", "score": content_score})
                time.sleep(0.2)
            
            # Sub-step: Structure validation  
            with mlflow.start_span(name="structure_validation") as substep2:
                structure_score = 0.9 if "healthcare" in final_synthesis.lower() else 0.6
                substep2.set_attributes({"validation_type": "structure", "score": structure_score})
                time.sleep(0.2)
            
            # Sub-step: Completeness validation
            with mlflow.start_span(name="completeness_validation") as substep3:
                completeness_score = 0.8
                substep3.set_attributes({"validation_type": "completeness", "score": completeness_score})
                time.sleep(0.2)
            
            overall_quality = (content_score + structure_score + completeness_score) / 3
            
            phase4.set_outputs({"overall_quality_score": overall_quality})
            phase4.set_attributes({
                "phase": "quality_validation",
                "validation_steps": 3,
                "quality_threshold": 0.75,
                "validation_passed": overall_quality > 0.75
            })
            
            print(f"   ✅ Quality validation completed (Score: {overall_quality:.2f})")
        
        return {
            "topic": main_topic,
            "analysis": topic_analysis,
            "research_areas": len(research_areas),
            "research_results": research_results,
            "final_synthesis": final_synthesis,
            "quality_score": overall_quality,
            "workflow_phases": 4
        }
    
    # Execute the complex workflow
    result = complex_research_workflow()
    
    print("\n✅ Advanced workflow trace created successfully!")
    print(f"📄 Main Topic: {result['topic']}")
    print(f"🔬 Research Areas Processed: {result['research_areas']}")
    print(f"📊 Final Quality Score: {result['quality_score']:.2f}")
    print(f"📝 Final Report Length: {len(result['final_synthesis'])} characters")
    print(f"⚡ Workflow Phases: {result['workflow_phases']}")
    print("💡 Check MLflow UI Traces tab to see the complex timeline!")
    print("🔍 Look for experiment: 'advanced-timeline-demo'")
    print("📈 You should see sequential phases with embedded parallel processing")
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
    advanced_tracing_example()


def run_all_examples():
    basic_examples()
    advanced_examples()
    print("\n🎉 All examples completed!")
    print("💡 Check MLFlow UI at http://localhost:5000 to view detailed traces")
