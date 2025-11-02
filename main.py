"""
Main application entry point for RAG Pipeline
"""

import os
import sys
import argparse
import subprocess
import time
import atexit
from pathlib import Path
from typing import Optional

# Add the src directory to Python path
project_root = Path(__file__).parent
src_path = project_root / "src"
sys.path.insert(0, str(src_path))

from src.core.settings import settings
from src.core.utils import logger_instance, SystemUtils
from src.core.document_processor import DocumentProcessor
from src.core.embedding_service import EmbeddingService
from src.core.rag_engine import RAGEngine, LLMClient
from src.ui.web_interface import RAGInterface

logger = logger_instance.get_logger("Main")

# Global variable to track Ollama process
ollama_process = None


def start_ollama_service():
    """Start Ollama service as a subprocess"""
    global ollama_process
    
    try:
        logger.info("Starting Ollama service...")
        
        # Start Ollama in a subprocess
        # Use CREATE_NO_WINDOW flag on Windows to prevent console popup
        if sys.platform == "win32":
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = subprocess.SW_HIDE
            
            ollama_process = subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                startupinfo=startupinfo,
                creationflags=subprocess.CREATE_NO_WINDOW
            )
        else:
            ollama_process = subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
        
        logger.info(f"Ollama service started (PID: {ollama_process.pid})")
        
        # Wait a moment for Ollama to initialize
        time.sleep(2)
        
        return True
        
    except FileNotFoundError:
        logger.error("Ollama executable not found. Please install Ollama from https://ollama.ai/")
        return False
    except Exception as e:
        logger.error(f"Error starting Ollama service: {e}")
        return False


def stop_ollama_service():
    """Stop Ollama service if it was started by this application"""
    global ollama_process
    
    if ollama_process:
        try:
            logger.info("Stopping Ollama service...")
            ollama_process.terminate()
            ollama_process.wait(timeout=5)
            logger.info("Ollama service stopped")
        except Exception as e:
            logger.error(f"Error stopping Ollama service: {e}")
            try:
                ollama_process.kill()
            except:
                pass


def check_ollama_service():
    """Check if Ollama service is running and start if needed"""
    try:
        logger.info("Checking Ollama service...")
        
        # Try to connect to Ollama
        llm_client = LLMClient()
        if llm_client.is_available():
            logger.info("Ollama service is already running")
            return True
        
        # Ollama not running, start it
        logger.info("Ollama service not detected, starting it now...")
        if not start_ollama_service():
            logger.error("Failed to start Ollama service")
            return False
        
        # Wait and verify it started successfully
        print("Waiting for Ollama service to initialize...")
        for i in range(60):
            time.sleep(1)
            if llm_client.is_available():
                logger.info("Ollama service detected and ready")
                return True
            if (i + 1) % 5 == 0:  # Print every 5 seconds
                print(f"  Checking... ({i+1}/60)")
        
        logger.warning("WARNING: Ollama service not detected. RAG system will not be able to answer questions.")
        logger.warning("   You can still process documents, but queries will fail until Ollama is started.")
        return False
        
    except Exception as e:
        logger.error(f"Error checking Ollama service: {e}")
        return False


def run_evaluation(config_name: str = "default"):
    """Run RAG evaluation using RAGAS"""
    try:
        from src.core.evaluation import RAGASEvaluator, MetricsTracker
        
        logger.info(f"Running evaluation for config: {config_name}")
        
        # Initialize services
        embedding_service = EmbeddingService()
        rag_engine = RAGEngine(embedding_service)
        
        if not rag_engine.initialize():
            logger.error("RAG engine not ready. Please process documents first.")
            return False
        
        # Initialize evaluation
        evaluator = RAGASEvaluator(rag_engine)
        tracker = MetricsTracker()
        
        # Run evaluation
        result = evaluator.run_evaluation(config_name)
        tracker.add_result(result)
        
        # Display results
        print(f"\\n=== Evaluation Results: {config_name} ===")
        print(f"Average Score: {result.average_score:.3f}")
        print(f"Total Questions: {result.total_questions}")
        print(f"\\nMetrics:")
        for metric_name, score in result.metrics.items():
            print(f"  {metric_name}: {score:.3f}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error running evaluation: {e}")
        return False


def run_ab_test(
    experiment_name: str,
    config_a_params: str,
    config_b_params: str
):
    """Run A/B test experiment"""
    try:
        from src.core.evaluation import RAGASEvaluator, MetricsTracker, ABTester
        import json
        
        logger.info(f"Running A/B test: {experiment_name}")
        
        # Initialize services
        embedding_service = EmbeddingService()
        rag_engine = RAGEngine(embedding_service)
        
        if not rag_engine.initialize():
            logger.error("RAG engine not ready. Please process documents first.")
            return False
        
        # Parse config parameters
        config_a = json.loads(config_a_params)
        config_b = json.loads(config_b_params)
        
        # Initialize evaluation components
        evaluator = RAGASEvaluator(rag_engine)
        tracker = MetricsTracker()
        ab_tester = ABTester(rag_engine, evaluator, tracker)
        
        # Run experiment
        results = ab_tester.run_experiment(
            experiment_name=experiment_name,
            config_a=config_a,
            config_b=config_b
        )
        
        # Display results
        print(f"\\n=== A/B Test Results: {experiment_name} ===")
        print(f"Winner: Configuration {results['winner']}")
        print(f"Improvement: +{results['improvement']:.3f}")
        print(f"\\nConfiguration A:")
        print(f"  Score: {results['results']['A']['average_score']:.3f}")
        print(f"  Metrics: {results['results']['A']['metrics']}")
        print(f"\\nConfiguration B:")
        print(f"  Score: {results['results']['B']['average_score']:.3f}")
        print(f"  Metrics: {results['results']['B']['metrics']}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error running A/B test: {e}")
        return False


def setup_directories():
    """Create necessary directories"""
    try:
        settings.create_directories()
        logger.info("Directories created successfully")
        return True
    except Exception as e:
        logger.error(f"Error creating directories: {e}")
        return False


def validate_dependencies():
    """Validate required dependencies and configurations"""
    logger.info("Validating dependencies...")
    
    issues = []
    
    # Check Tesseract installation
    if not settings.validate_tesseract():
        issues.append(f"Tesseract not found at: {settings.ocr['tesseract_path']}")
    
    # Check input directory
    if not os.path.exists(settings.documents.input_dir):
        logger.warning(f"Input directory not found: {settings.documents.input_dir}")
        os.makedirs(settings.documents.input_dir, exist_ok=True)
        logger.info(f"Created input directory: {settings.documents.input_dir}")
    
    # Check for documents
    input_path = Path(settings.documents.input_dir)
    pdf_files = list(input_path.glob("*.pdf"))
    txt_files = list(input_path.glob("*.txt"))
    
    if not pdf_files and not txt_files:
        issues.append(f"No documents found in {settings.documents.input_dir}")
    
    if issues:
        logger.warning("Validation issues found:")
        for issue in issues:
            logger.warning(f"  - {issue}")
    else:
        logger.info("All dependencies validated successfully")
    
    return len(issues) == 0


def process_documents_cli():
    """Process documents via command line"""
    logger.info("Processing documents...")
    
    try:
        processor = DocumentProcessor()
        results = processor.process_directory()
        
        if not results:
            logger.warning("No documents processed")
            return False
        
        # Load processed chunks
        chunks = processor.load_processed_documents()
        
        if not chunks:
            logger.error("No text chunks extracted")
            return False
        
        # Build embedding index
        logger.info("Building vector index...")
        embedding_service = EmbeddingService()
        success = embedding_service.build_index(chunks)
        
        if success:
            logger.info(f"Successfully processed {len(chunks)} chunks from {len(results)} documents")
        else:
            logger.error("Failed to build vector index")
        
        return success
        
    except Exception as e:
        logger.error(f"Error processing documents: {e}")
        return False


from typing import Optional

def run_cli_query(question: str, temperature: Optional[float] = None):
    """Run a single query via CLI"""
    try:
        # Initialize RAG engine
        embedding_service = EmbeddingService()
        rag_engine = RAGEngine(embedding_service)
        
        if not rag_engine.initialize():
            logger.error("RAG engine not ready. Please process documents first.")
            return
        
        # Process query
        response = rag_engine.query(question, temperature=temperature)
        
        if response.success:
            print(f"\\nQuestion: {question}")
            print(f"Answer: {response.answer}")
            
            if response.sources:
                print(f"\\nSources: {', '.join(response.sources)}")
            
            if response.metadata:
                print(f"Processing time: {response.metadata.get('processing_time', 0):.2f}s")
        else:
            print(f"Error: {response.error_message}")
            
    except Exception as e:
        logger.error(f"Error processing query: {e}")


def launch_web_interface(share: bool = False, debug: bool = False):
    """Launch the web interface"""
    try:
        logger.info("Launching web interface...")
        interface = RAGInterface()
        interface.launch(share=share, debug=debug)
        
    except KeyboardInterrupt:
        logger.info("Shutting down gracefully...")
    except Exception as e:
        logger.error(f"Error launching web interface: {e}")
        raise


def launch_eval_dashboard(share: bool = False):
    """Launch the evaluation dashboard"""
    try:
        from src.ui.evaluation_dashboard import EvaluationDashboard
        
        logger.info("Launching evaluation dashboard...")
        dashboard = EvaluationDashboard()
        dashboard.launch(share=share)
        
    except KeyboardInterrupt:
        logger.info("Shutting down gracefully...")
    except Exception as e:
        logger.error(f"Error launching evaluation dashboard: {e}")
        raise


def show_stats():
    """Show system statistics"""
    try:
        embedding_service = EmbeddingService()
        rag_engine = RAGEngine(embedding_service)
        
        if rag_engine.initialize():
            stats = rag_engine.get_stats()
            
            print("\\n=== RAG Pipeline Statistics ===")
            print(f"Status: {'Ready' if stats['is_ready'] else 'Not Ready'}")
            print(f"LLM Model: {stats['llm_model']} ({'Available' if stats['llm_available'] else 'Unavailable'})")
            
            embedding_stats = stats.get('embedding_service', {})
            print(f"Embedding Model: {embedding_stats.get('embedding_model', 'Unknown')}")
            print(f"Vector Index: {embedding_stats.get('total_vectors', 0)} vectors")
            print(f"Index Status: {embedding_stats.get('status', 'Unknown')}")
            
        else:
            print("RAG system not ready. Please process documents first.")
            
    except Exception as e:
        logger.error(f"Error getting stats: {e}")


def main():
    """Main application entry point"""
    parser = argparse.ArgumentParser(
        description="Local RAG Pipeline - Retrieval Augmented Generation with local documents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                          # Launch web interface
  python main.py --process                # Process documents and build index
  python main.py --query "What is...?"    # Ask a question via CLI
  python main.py --stats                  # Show system statistics
  python main.py --web --share            # Launch web interface with sharing
        """
    )
    
    # Main actions
    parser.add_argument(
        '--web', 
        action='store_true', 
        help='Launch web interface (default action)'
    )
    
    parser.add_argument(
        '--process', 
        action='store_true', 
        help='Process documents and build vector index'
    )
    
    parser.add_argument(
        '--query', 
        type=str, 
        help='Ask a question via command line'
    )
    
    parser.add_argument(
        '--stats', 
        action='store_true', 
        help='Show system statistics'
    )
    
    parser.add_argument(
        '--evaluate',
        action='store_true',
        help='Run RAGAS evaluation on test set'
    )
    
    parser.add_argument(
        '--ab-test',
        type=str,
        metavar='EXPERIMENT_NAME',
        help='Run A/B test experiment'
    )
    
    parser.add_argument(
        '--config-a',
        type=str,
        help='Configuration A parameters as JSON (for A/B testing)'
    )
    
    parser.add_argument(
        '--config-b',
        type=str,
        help='Configuration B parameters as JSON (for A/B testing)'
    )
    
    parser.add_argument(
        '--eval-config',
        type=str,
        default='default',
        help='Configuration name for evaluation'
    )
    
    parser.add_argument(
        '--eval-dashboard',
        action='store_true',
        help='Launch evaluation dashboard'
    )
    
    # Options
    parser.add_argument(
        '--temperature', 
        type=float, 
        default=None,
        help='LLM temperature for responses (0.0-1.0)'
    )
    
    parser.add_argument(
        '--share', 
        action='store_true', 
        help='Create shareable link for web interface'
    )
    
    parser.add_argument(
        '--debug', 
        action='store_true', 
        help='Enable debug mode'
    )
    
    parser.add_argument(
        '--config', 
        type=str, 
        help='Path to configuration file'
    )
    
    args = parser.parse_args()
    
    # Override config if provided
    if args.config:
        from src.core.settings import Settings
        global settings
        settings = Settings(args.config)
    
    # Setup
    logger.info(f"Starting RAG Pipeline v{settings.app['version']}")
    
    # Check system memory
    import psutil
    memory = psutil.virtual_memory()
    available_gb = memory.available / (1024**3)
    total_gb = memory.total / (1024**3)
    logger.info(f"System memory: {available_gb:.2f} GB available / {total_gb:.2f} GB total")
    
    if available_gb < 6.0:
        logger.warning("⚠️  LOW MEMORY WARNING")
        logger.warning(f"Only {available_gb:.2f} GB available. RAG Pipeline needs ~5.8GB for:")
        logger.warning("  - Embedding model: ~400MB")
        logger.warning("  - Reranking model: ~400MB")
        logger.warning("  - LLM (Ollama): ~5GB")
        logger.warning("Consider closing other applications or disabling reranking in config.yaml")
    
    # Register cleanup handler to stop Ollama when application exits
    atexit.register(stop_ollama_service)
    
    if not setup_directories():
        logger.error("Failed to setup directories")
        return 1
    
    # Validate dependencies (with warnings only)
    validate_dependencies()
    
    # Check Ollama service (except for standalone operations that don't need it)
    if not (args.process or args.stats):
        check_ollama_service()
    
    # Execute based on arguments
    try:
        if args.process:
            success = process_documents_cli()
            return 0 if success else 1
        
        elif args.query:
            run_cli_query(args.query, args.temperature)
            return 0
        
        elif args.stats:
            show_stats()
            return 0
        
        elif args.evaluate:
            success = run_evaluation(args.eval_config)
            return 0 if success else 1
        
        elif args.ab_test:
            if not args.config_a or not args.config_b:
                logger.error("A/B testing requires --config-a and --config-b parameters")
                return 1
            success = run_ab_test(args.ab_test, args.config_a, args.config_b)
            return 0 if success else 1
        
        elif args.eval_dashboard:
            launch_eval_dashboard(share=args.share)
            return 0
        
        else:
            # Default action: launch web interface
            launch_web_interface(share=args.share, debug=args.debug)
            return 0
            
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        return 0
    except Exception as e:
        logger.error(f"Application error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())