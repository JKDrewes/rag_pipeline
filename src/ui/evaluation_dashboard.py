"""
Evaluation Dashboard for RAG Pipeline
Provides visualization of RAGAS metrics, trends, and A/B test results
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

import gradio as gr
import pandas as pd

from src.core.settings import settings
from src.core.utils import logger_instance
from src.core.evaluation import RAGASEvaluator, MetricsTracker, ABTester
from src.core.embedding_service import EmbeddingService
from src.core.rag_engine import RAGEngine

logger = logger_instance.get_logger("EvalDashboard")


class EvaluationDashboard:
    """Gradio dashboard for RAG evaluation"""
    
    def __init__(self):
        """Initialize evaluation dashboard"""
        self.tracker = MetricsTracker()
        
        # Initialize RAG components (lazy loading)
        self._embedding_service = None
        self._rag_engine = None
        self._evaluator = None
        self._ab_tester = None
    
    def _initialize_rag(self) -> bool:
        """Initialize RAG components if not already initialized"""
        try:
            # If RAG engine not set, create it
            if self._rag_engine is None:
                self._embedding_service = EmbeddingService()
                self._rag_engine = RAGEngine(self._embedding_service)
                
                if not self._rag_engine.initialize():
                    return False
            
            # Always ensure evaluator and AB tester are initialized
            if self._evaluator is None:
                self._evaluator = RAGASEvaluator(self._rag_engine)
            
            if self._ab_tester is None:
                self._ab_tester = ABTester(self._rag_engine, self._evaluator, self.tracker)
            
            return True
            
        except Exception as e:
            logger.error(f"Error initializing RAG components: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
    
    def get_metrics_history(self) -> pd.DataFrame:
        """Get metrics history as DataFrame"""
        history = self.tracker.get_history()
        
        if not history:
            return pd.DataFrame()
        
        # Flatten metrics for DataFrame
        rows = []
        for entry in history:
            row = {
                'timestamp': entry['timestamp'],
                'config': entry['config_name'],
                'avg_score': entry['average_score'],
                'total_questions': entry['total_questions']
            }
            # Add individual metrics
            row.update(entry['metrics'])
            rows.append(row)
        
        df = pd.DataFrame(rows)
        
        # Sort by timestamp
        if not df.empty:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.sort_values('timestamp')
        
        return df
    
    def get_experiments_history(self) -> pd.DataFrame:
        """Get A/B test experiments as DataFrame"""
        experiments = self._ab_tester.get_experiments() if self._ab_tester else []
        
        if not experiments:
            return pd.DataFrame()
        
        rows = []
        for exp in experiments:
            row = {
                'timestamp': exp['timestamp'],
                'experiment': exp['experiment_name'],
                'winner': exp['winner'],
                'improvement': exp['improvement'],
                'config_a_score': exp['results']['A']['average_score'],
                'config_b_score': exp['results']['B']['average_score']
            }
            rows.append(row)
        
        df = pd.DataFrame(rows)
        
        if not df.empty:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.sort_values('timestamp')
        
        return df
    
    def format_metrics_display(self) -> str:
        """Format metrics history for display"""
        df = self.get_metrics_history()
        
        if df.empty:
            return "No evaluation history found. Run an evaluation first."
        
        # Get latest metrics
        latest = df.iloc[-1]
        
        output = f"### Latest Evaluation\\n\\n"
        output += f"**Configuration:** {latest['config']}\\n"
        output += f"**Timestamp:** {latest['timestamp']}\\n"
        output += f"**Average Score:** {latest['avg_score']:.3f}\\n"
        output += f"**Questions:** {latest['total_questions']}\\n\\n"
        
        output += "**Metrics:**\\n"
        metric_cols = [col for col in df.columns if col not in ['timestamp', 'config', 'avg_score', 'total_questions']]
        for metric in metric_cols:
            output += f"- {metric}: {latest[metric]:.3f}\\n"
        
        # Show trend if multiple evaluations
        if len(df) > 1:
            output += f"\\n### Trend\\n\\n"
            prev = df.iloc[-2]
            change = latest['avg_score'] - prev['avg_score']
            emoji = "📈" if change > 0 else "📉" if change < 0 else "➡️"
            output += f"{emoji} Change from previous: {change:+.3f}\\n"
        
        return output
    
    def format_experiments_display(self) -> str:
        """Format experiments history for display"""
        df = self.get_experiments_history()
        
        if df.empty:
            return "No A/B test experiments found."
        
        output = "### A/B Test Experiments\\n\\n"
        
        for _, exp in df.iterrows():
            output += f"**{exp['experiment']}** ({exp['timestamp']})\\n"
            output += f"- Winner: Configuration {exp['winner']}\\n"
            output += f"- Improvement: +{exp['improvement']:.3f}\\n"
            output += f"- Config A Score: {exp['config_a_score']:.3f}\\n"
            output += f"- Config B Score: {exp['config_b_score']:.3f}\\n\\n"
        
        return output
    
    def run_evaluation_ui(self, config_name: str, progress=gr.Progress()) -> Tuple[str, pd.DataFrame]:
        """Run evaluation from UI"""
        try:
            progress(0.1, desc="Initializing RAG components...")
            
            if not self._initialize_rag():
                return "Error: RAG system not ready. Process documents first.", pd.DataFrame()
            
            if not self._evaluator:
                return "Error: Evaluator not initialized.", pd.DataFrame()
            
            progress(0.3, desc="Loading test set...")
            
            # Run evaluation
            result = self._evaluator.run_evaluation(config_name)
            self.tracker.add_result(result)
            
            progress(1.0, desc="Complete!")
            
            # Format results
            output = f"### Evaluation Complete\n\n"
            output += f"**Configuration:** {config_name}\n"
            output += f"**Average Score:** {result.average_score:.3f}\n"
            output += f"**Questions:** {result.total_questions}\n\n"
            output += "**Metrics:**\n"
            for metric, score in result.metrics.items():
                output += f"- {metric}: {score:.3f}\n"
            
            # Get updated metrics history as DataFrame
            metrics_df = self.get_metrics_history()
            
            return output, metrics_df
            
        except Exception as e:
            logger.error(f"Error running evaluation: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return f"Error: {str(e)}", pd.DataFrame()
    
    def run_ab_test_ui(
        self,
        experiment_name: str,
        config_a_json: str,
        config_b_json: str,
        progress=gr.Progress()
    ) -> Tuple[str, pd.DataFrame]:
        """Run A/B test from UI"""
        try:
            progress(0.1, desc="Initializing...")
            
            if not self._initialize_rag():
                return "Error: RAG system not ready. Process documents first.", pd.DataFrame()
            
            if not self._ab_tester:
                return "Error: A/B tester not initialized.", pd.DataFrame()
            
            # Parse configs
            config_a = json.loads(config_a_json)
            config_b = json.loads(config_b_json)
            
            progress(0.3, desc="Running configuration A...")
            
            # Run experiment
            results = self._ab_tester.run_experiment(
                experiment_name=experiment_name,
                config_a=config_a,
                config_b=config_b
            )
            
            progress(1.0, desc="Complete!")
            
            # Format results
            output = f"### A/B Test Complete\n\n"
            output += f"**Experiment:** {experiment_name}\n"
            output += f"**Winner:** Configuration {results['winner']}\n"
            output += f"**Improvement:** +{results['improvement']:.3f}\n\n"
            
            output += "**Configuration A:**\n"
            output += f"- Score: {results['results']['A']['average_score']:.3f}\n"
            for metric, score in results['results']['A']['metrics'].items():
                output += f"  - {metric}: {score:.3f}\n"
            output += "\n"
            
            output += "**Configuration B:**\n"
            output += f"- Score: {results['results']['B']['average_score']:.3f}\n"
            for metric, score in results['results']['B']['metrics'].items():
                output += f"  - {metric}: {score:.3f}\n"
            
            # Get updated experiments history as DataFrame
            experiments_df = self.get_experiments_history()
            
            return output, experiments_df
            
        except json.JSONDecodeError:
            return "Error: Invalid JSON in configuration", pd.DataFrame()
        except Exception as e:
            logger.error(f"Error running A/B test: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return f"Error: {str(e)}", pd.DataFrame()
    
    def create_interface(self) -> gr.Blocks:
        """Create Gradio interface for evaluation dashboard"""
        
        with gr.Blocks(title="RAG Evaluation Dashboard") as interface:
            gr.Markdown("# 📊 RAG Evaluation Dashboard")
            gr.Markdown("Monitor and improve your RAG pipeline using RAGAS metrics")
            
            with gr.Tabs():
                # Metrics History Tab
                with gr.Tab("📈 Metrics History"):
                    gr.Markdown("### Evaluation History")
                    
                    metrics_display = gr.Markdown(self.format_metrics_display())
                    
                    with gr.Row():
                        refresh_btn = gr.Button("🔄 Refresh", size="sm")
                    
                    refresh_btn.click(
                        fn=lambda: self.format_metrics_display(),
                        outputs=metrics_display
                    )
                    
                    gr.Markdown("### Metrics Table")
                    metrics_table = gr.Dataframe(
                        value=self.get_metrics_history(),
                        label="All Evaluations"
                    )
                
                # Run Evaluation Tab
                with gr.Tab("▶️ Run Evaluation"):
                    gr.Markdown("### Run RAGAS Evaluation")
                    gr.Markdown("Evaluate your RAG pipeline on the test set using RAGAS metrics.")
                    
                    config_name_input = gr.Textbox(
                        label="Configuration Name",
                        value="default",
                        placeholder="e.g., hybrid_enabled, reranking_disabled"
                    )
                    
                    run_eval_btn = gr.Button("🚀 Run Evaluation", variant="primary")
                    
                    eval_output = gr.Markdown(label="Results")
                    
                    run_eval_btn.click(
                        fn=self.run_evaluation_ui,
                        inputs=[config_name_input],
                        outputs=[eval_output, metrics_display]
                    )
                
                # A/B Testing Tab
                with gr.Tab("🔬 A/B Testing"):
                    gr.Markdown("### Run A/B Test Experiment")
                    gr.Markdown("Compare two different configurations to find the best settings.")
                    
                    experiment_name_input = gr.Textbox(
                        label="Experiment Name",
                        placeholder="e.g., hybrid_vs_semantic"
                    )
                    
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("**Configuration A**")
                            config_a_input = gr.Code(
                                value='{"hybrid_search.enabled": true}',
                                language="json",
                                label="Config A (JSON)"
                            )
                        
                        with gr.Column():
                            gr.Markdown("**Configuration B**")
                            config_b_input = gr.Code(
                                value='{"hybrid_search.enabled": false}',
                                language="json",
                                label="Config B (JSON)"
                            )
                    
                    run_ab_btn = gr.Button("🔬 Run A/B Test", variant="primary")
                    
                    ab_output = gr.Markdown(label="Results")
                    
                    experiments_display = gr.Markdown(
                        self.format_experiments_display(),
                        label="Experiment History"
                    )
                    
                    run_ab_btn.click(
                        fn=self.run_ab_test_ui,
                        inputs=[experiment_name_input, config_a_input, config_b_input],
                        outputs=[ab_output, experiments_display]
                    )
                
                # Documentation Tab
                with gr.Tab("📚 Documentation"):
                    gr.Markdown("""
                    ### RAGAS Metrics
                    
                    **Faithfulness** (0-1)
                    - Measures if the answer is grounded in the retrieved context
                    - Higher = answer uses information from context, not hallucinated
                    
                    **Answer Relevancy** (0-1)
                    - Measures if the answer addresses the question
                    - Higher = answer is on-topic and relevant
                    
                    **Context Precision** (0-1)
                    - Measures if relevant chunks are ranked higher
                    - Higher = retrieval ranks relevant information first
                    
                    **Context Recall** (0-1)
                    - Measures if all relevant information was retrieved
                    - Higher = retrieval found all necessary context
                    
                    ### Creating Test Sets
                    
                    Edit `data/evaluation/test_set.json`:
                    
                    ```json
                    [
                      {
                        "question": "What is X?",
                        "ground_truth": "X is..."
                      }
                    ]
                    ```
                    
                    **Tips:**
                    - Include 10-50 diverse questions
                    - Cover all document topics
                    - Write clear, accurate ground truth answers
                    - Mix factual, inferential, and comparative questions
                    
                    ### A/B Testing Examples
                    
                    **Test Hybrid Search:**
                    - Config A: `{"hybrid_search.enabled": true}`
                    - Config B: `{"hybrid_search.enabled": false}`
                    
                    **Test Reranking:**
                    - Config A: `{"reranking.enabled": true}`
                    - Config B: `{"reranking.enabled": false}`
                    
                    **Test Top-K:**
                    - Config A: `{"top_k": 5}`
                    - Config B: `{"top_k": 10}`
                    """)
        
        return interface
    
    def launch(self, **kwargs):
        """Launch the evaluation dashboard"""
        interface = self.create_interface()
        interface.launch(**kwargs)


def main():
    """Launch evaluation dashboard standalone"""
    dashboard = EvaluationDashboard()
    dashboard.launch(share=False)


if __name__ == "__main__":
    main()
