"""
RAG Evaluation Module using RAGAS
Provides automated evaluation, metrics tracking, and A/B testing capabilities
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from dataclasses import dataclass, asdict
import asyncio
from concurrent.futures import ThreadPoolExecutor
import multiprocessing

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="langchain")

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_community.llms import Ollama
from langchain_community.embeddings import HuggingFaceEmbeddings

from src.core.settings import settings, EvaluationLLMConfig
from src.core.utils import logger_instance

logger = logger_instance.get_logger("Evaluation")


@dataclass
class EvaluationResult:
    """Single evaluation result"""
    timestamp: str
    config_name: str
    metrics: Dict[str, float]
    total_questions: int
    average_score: float


@dataclass
class TestCase:
    """Single test case for evaluation"""
    question: str
    ground_truth: str
    contexts: Optional[List[str]] = None
    answer: Optional[str] = None


class RAGASEvaluator:
    """RAGAS-based RAG evaluation system"""
    
    def __init__(self, rag_engine=None):
        """
        Initialize RAGAS evaluator
        
        Args:
            rag_engine: RAGEngine instance for generating answers
        """
        self.rag_engine = rag_engine
        self.eval_config = settings.evaluation
        
        # Initialize Ollama LLM for RAGAS with longer timeout
        llm_config = self.eval_config.llm or EvaluationLLMConfig()
        
        # Use eval model from config (falls back to environment variable, then llm_config.model)
        import os
        eval_model = llm_config.model or settings.llm.eval_model or os.getenv('OLLAMA_EVAL_MODEL', 'tinyllama')
        
        self.llm = LangchainLLMWrapper(
            Ollama(
                model=eval_model,
                temperature=llm_config.temperature,
                base_url="http://localhost:11434",
                timeout=120  # 2 minutes timeout per request
            )
        )
        logger.info(f"Initialized Ollama LLM for evaluation: {eval_model}")
        
        # Initialize HuggingFace embeddings for RAGAS (using same model as RAG system)
        self.embeddings = LangchainEmbeddingsWrapper(
            HuggingFaceEmbeddings(
                model_name=settings.embedding.name,
                model_kwargs={'device': settings.embedding.device}
            )
        )
        
        # Map metric names to RAGAS metric objects
        self.metric_map = {
            'faithfulness': faithfulness,
            'answer_relevancy': answer_relevancy,
            'context_precision': context_precision,
            'context_recall': context_recall
        }
        
        # Get enabled metrics
        metric_names = self.eval_config.metrics or ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        self.metrics = [
            self.metric_map[name] for name in metric_names 
            if name in self.metric_map
        ]
        
        logger.info(f"Initialized RAGAS evaluator with metrics: {self.eval_config.metrics}")
    
    def load_test_set(self, path: Optional[str] = None) -> List[TestCase]:
        """
        Load test set from JSON file
        
        Args:
            path: Path to test set JSON (default: from config)
            
        Returns:
            List of TestCase objects
        """
        test_path = Path(path or self.eval_config.test_set_path)
        
        if not test_path.exists():
            logger.warning(f"Test set not found: {test_path}")
            return []
        
        with open(test_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        test_cases = [TestCase(**case) for case in data]
        logger.info(f"Loaded {len(test_cases)} test cases from {test_path}")
        return test_cases
    
    def generate_answers(self, test_cases: List[TestCase]) -> List[TestCase]:
        """
        Generate answers for test cases using RAG engine
        
        Args:
            test_cases: List of test cases
            
        Returns:
            Test cases with generated answers and contexts
        """
        if not self.rag_engine:
            raise ValueError("RAG engine not provided - cannot generate answers")
        
        logger.info(f"Generating answers for {len(test_cases)} test cases...")
        
        for i, test_case in enumerate(test_cases):
            try:
                # Query RAG engine
                result = self.rag_engine.query(test_case.question)
                
                # Check if we got a valid response
                if not result.answer or not result.context_chunks:
                    logger.warning(f"Test case {i+1}/{len(test_cases)}: Empty response from RAG engine (possible memory issue)")
                
                # Extract answer and contexts from RAGResponse object
                test_case.answer = result.answer
                test_case.contexts = [chunk.content for chunk in result.context_chunks]
                
                logger.info(f"Generated answer for test case {i+1}/{len(test_cases)}")
                
            except Exception as e:
                logger.error(f"Error generating answer for test case {i+1}: {e}")
                import traceback
                logger.error(traceback.format_exc())
                test_case.answer = ""
                test_case.contexts = []
        
        # Unload Ollama model after all answers generated to free memory for RAGAS evaluation
        try:
            import requests
            import time
            requests.post("http://localhost:11434/api/generate", 
                        json={"model": "", "keep_alive": 0}, 
                        timeout=5)
            logger.info("Unloaded model to free memory for RAGAS evaluation")
            time.sleep(3)  # Give OS time to reclaim memory
        except Exception as e:
            logger.warning(f"Could not unload model: {e}")
        
        return test_cases
    
    def evaluate_test_set(
        self, 
        test_cases: List[TestCase],
        config_name: str = "default"
    ) -> EvaluationResult:
        """
        Evaluate test cases using RAGAS metrics
        
        Args:
            test_cases: List of test cases with answers and contexts
            config_name: Name of configuration being evaluated
            
        Returns:
            EvaluationResult with metrics
        """
        logger.info(f"Evaluating {len(test_cases)} test cases with RAGAS...")
        
        # Check available memory
        import psutil
        memory = psutil.virtual_memory()
        available_gb = memory.available / (1024**3)
        logger.info(f"Available system memory: {available_gb:.2f} GB")
        
        if available_gb < 5.0:
            logger.warning(f"⚠️  Low memory warning: Only {available_gb:.2f} GB available. Ollama gemma3:4b requires ~5GB.")
            logger.warning("Consider closing other applications or using a smaller model.")
        
        # Check if Ollama is responding
        try:
            import requests
            response = requests.get("http://localhost:11434/api/tags", timeout=5)
            if response.status_code != 200:
                logger.warning(f"Ollama health check returned status {response.status_code}")
        except Exception as e:
            logger.error(f"Ollama health check failed: {e}")
            raise RuntimeError("Ollama service is not responding. Please ensure Ollama is running.")
        
        # Prepare data for RAGAS
        data = {
            'question': [tc.question for tc in test_cases],
            'answer': [tc.answer or "" for tc in test_cases],
            'contexts': [tc.contexts or [] for tc in test_cases],
            'ground_truth': [tc.ground_truth for tc in test_cases]
        }
        
        # Create dataset
        dataset = Dataset.from_dict(data)
        
        logger.info(f"Starting RAGAS evaluation with {len(test_cases)} test cases")
        logger.info(f"Metrics to evaluate: {[m.name for m in self.metrics]}")
        logger.info("Processing sequentially to avoid overwhelming Ollama...")
        
        # Run evaluation with sequential processing (max_workers=1)
        try:
            from ragas.run_config import RunConfig
            
            # Use single worker for sequential processing to avoid overwhelming Ollama
            run_config = RunConfig(max_workers=1, timeout=180)
            
            logger.info("Using sequential processing with 1 worker")
            
            # Use evaluate with sequential processing
            results = evaluate(
                dataset,
                metrics=self.metrics,
                llm=self.llm,
                embeddings=self.embeddings,
                raise_exceptions=False,  # Continue on errors
                run_config=run_config
            )
            logger.info("RAGAS evaluation completed successfully")
            
            # Extract metrics from results
            # RAGAS returns results as a dict-like object with metric names as keys
            metric_names = self.eval_config.metrics or []
            metrics = {}
            for metric_name in metric_names:
                try:
                    score = results[metric_name]
                    # Handle both single values and lists
                    if isinstance(score, (list, tuple)):
                        metrics[metric_name] = float(sum(score) / len(score))
                    else:
                        metrics[metric_name] = float(score)
                except (KeyError, TypeError, ValueError) as e:
                    logger.warning(f"Could not extract metric {metric_name}: {e}")
                    continue
            
            # Calculate average score
            avg_score = sum(metrics.values()) / len(metrics) if metrics else 0.0
            
            # Create result
            result = EvaluationResult(
                timestamp=datetime.now().isoformat(),
                config_name=config_name,
                metrics=metrics,
                total_questions=len(test_cases),
                average_score=avg_score
            )
            
            logger.info(f"Evaluation complete - Average score: {avg_score:.3f}")
            logger.info(f"Metrics: {metrics}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error during evaluation: {e}")
            raise
    
    def run_evaluation(self, config_name: str = "default") -> EvaluationResult:
        """
        Run complete evaluation: load test set, generate answers, evaluate
        
        Args:
            config_name: Name of configuration being evaluated
            
        Returns:
            EvaluationResult
        """
        # Load test set
        test_cases = self.load_test_set()
        
        if not test_cases:
            raise ValueError("No test cases found")
        
        # Temporarily switch RAG engine to use eval model for answer generation
        import os
        eval_model = settings.llm.eval_model or os.getenv('OLLAMA_EVAL_MODEL', 'tinyllama')
        original_model = None
        
        if eval_model and self.rag_engine:
            original_model = self.rag_engine.llm_client.model_name
            logger.info(f"Switching to {eval_model} for answer generation to save memory")
            self.rag_engine.llm_client.model_name = eval_model
        
        try:
            # Generate answers
            test_cases = self.generate_answers(test_cases)
        finally:
            # Restore original model
            if original_model and self.rag_engine:
                self.rag_engine.llm_client.model_name = original_model
                logger.info(f"Restored original model: {original_model}")
        
        # Evaluate
        result = self.evaluate_test_set(test_cases, config_name)
        
        return result


class MetricsTracker:
    """Track evaluation metrics over time"""
    
    def __init__(self, history_path: Optional[str] = None):
        """
        Initialize metrics tracker
        
        Args:
            history_path: Path to metrics history JSON
        """
        self.history_path = Path(
            history_path or settings.evaluation.metrics_history_path
        )
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Load existing history
        self.history = self._load_history()
    
    def _load_history(self) -> List[Dict[str, Any]]:
        """Load metrics history from file"""
        if not self.history_path.exists():
            return []
        
        try:
            with open(self.history_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading metrics history: {e}")
            return []
    
    def _save_history(self):
        """Save metrics history to file"""
        try:
            with open(self.history_path, 'w', encoding='utf-8') as f:
                json.dump(self.history, f, indent=2)
            logger.info(f"Saved metrics history to {self.history_path}")
        except Exception as e:
            logger.error(f"Error saving metrics history: {e}")
    
    def add_result(self, result: EvaluationResult):
        """
        Add evaluation result to history
        
        Args:
            result: EvaluationResult to add
        """
        self.history.append(asdict(result))
        self._save_history()
        logger.info(f"Added evaluation result for '{result.config_name}' to history")
    
    def get_history(
        self, 
        config_name: Optional[str] = None,
        limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Get metrics history
        
        Args:
            config_name: Filter by configuration name
            limit: Limit number of results
            
        Returns:
            List of evaluation results
        """
        history = self.history
        
        # Filter by config name
        if config_name:
            history = [h for h in history if h['config_name'] == config_name]
        
        # Apply limit
        if limit:
            history = history[-limit:]
        
        return history
    
    def get_latest(self, config_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Get latest evaluation result"""
        history = self.get_history(config_name=config_name, limit=1)
        return history[0] if history else None
    
    def compare_configs(self, config_names: List[str]) -> Dict[str, Any]:
        """
        Compare metrics across different configurations
        
        Args:
            config_names: List of configuration names to compare
            
        Returns:
            Comparison data
        """
        comparison = {}
        
        for config_name in config_names:
            latest = self.get_latest(config_name)
            if latest:
                comparison[config_name] = latest
        
        return comparison


class ABTester:
    """A/B testing for different RAG configurations"""
    
    def __init__(self, rag_engine, evaluator: RAGASEvaluator, tracker: MetricsTracker):
        """
        Initialize A/B tester
        
        Args:
            rag_engine: RAGEngine instance
            evaluator: RAGASEvaluator instance
            tracker: MetricsTracker instance
        """
        self.rag_engine = rag_engine
        self.evaluator = evaluator
        self.tracker = tracker
        
        ab_testing_config = settings.evaluation.ab_testing
        if ab_testing_config:
            self.experiments_path = Path(ab_testing_config.experiments_path)
        else:
            self.experiments_path = Path("data/evaluation/experiments.json")
        self.experiments_path.parent.mkdir(parents=True, exist_ok=True)
    
    def run_experiment(
        self,
        experiment_name: str,
        config_a: Dict[str, Any],
        config_b: Dict[str, Any],
        config_a_name: str = "A",
        config_b_name: str = "B"
    ) -> Dict[str, Any]:
        """
        Run A/B test experiment
        
        Args:
            experiment_name: Name of experiment
            config_a: Configuration A settings
            config_b: Configuration B settings
            config_a_name: Label for config A
            config_b_name: Label for config B
            
        Returns:
            Experiment results with comparison
        """
        logger.info(f"Starting A/B experiment: {experiment_name}")
        
        results = {
            'experiment_name': experiment_name,
            'timestamp': datetime.now().isoformat(),
            'configs': {
                config_a_name: config_a,
                config_b_name: config_b
            },
            'results': {}
        }
        
        # Test configuration A
        logger.info(f"Testing configuration {config_a_name}...")
        self._apply_config(config_a)
        result_a = self.evaluator.run_evaluation(f"{experiment_name}_{config_a_name}")
        self.tracker.add_result(result_a)
        results['results'][config_a_name] = asdict(result_a)
        
        # Test configuration B
        logger.info(f"Testing configuration {config_b_name}...")
        self._apply_config(config_b)
        result_b = self.evaluator.run_evaluation(f"{experiment_name}_{config_b_name}")
        self.tracker.add_result(result_b)
        results['results'][config_b_name] = asdict(result_b)
        
        # Compare results
        results['winner'] = config_a_name if result_a.average_score > result_b.average_score else config_b_name
        results['improvement'] = abs(result_a.average_score - result_b.average_score)
        
        logger.info(f"Experiment complete - Winner: {results['winner']} (+{results['improvement']:.3f})")
        
        # Save experiment
        self._save_experiment(results)
        
        return results
    
    def _apply_config(self, config: Dict[str, Any]):
        """Apply configuration settings to RAG engine"""
        # Update settings dynamically
        for key, value in config.items():
            if hasattr(settings.retrieval, key):
                setattr(settings.retrieval, key, value)
            elif '.' in key:
                # Handle nested settings (e.g., "hybrid_search.enabled")
                parts = key.split('.')
                obj = settings.retrieval
                for part in parts[:-1]:
                    obj = getattr(obj, part)
                setattr(obj, parts[-1], value)
        
        logger.info(f"Applied configuration: {config}")
    
    def _save_experiment(self, results: Dict[str, Any]):
        """Save experiment results"""
        # Load existing experiments
        experiments = []
        if self.experiments_path.exists():
            try:
                with open(self.experiments_path, 'r', encoding='utf-8') as f:
                    experiments = json.load(f)
            except Exception as e:
                logger.error(f"Error loading experiments: {e}")
        
        # Add new experiment
        experiments.append(results)
        
        # Save
        try:
            with open(self.experiments_path, 'w', encoding='utf-8') as f:
                json.dump(experiments, f, indent=2)
            logger.info(f"Saved experiment to {self.experiments_path}")
        except Exception as e:
            logger.error(f"Error saving experiment: {e}")
    
    def get_experiments(self) -> List[Dict[str, Any]]:
        """Get all experiments"""
        if not self.experiments_path.exists():
            return []
        
        try:
            with open(self.experiments_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading experiments: {e}")
            return []
