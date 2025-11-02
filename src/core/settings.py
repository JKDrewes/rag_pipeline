"""
Configuration management for RAG Pipeline
"""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional, List
from dataclasses import dataclass, field


def load_env_file(env_path: str = ".env"):
    """Load environment variables from .env file"""
    if not os.path.exists(env_path):
        return
    
    with open(env_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                # Remove quotes if present
                value = value.strip().strip('"').strip("'")
                os.environ[key] = value


@dataclass
@dataclass
class ModelConfig:
    """Model configuration"""
    name: str
    url: str = ""
    max_tokens: int = 8192
    safety_margin: int = 200
    default_temperature: float = 0.3
    timeout: int = 120
    device: str = "cpu"
    eval_model: str = "tinyllama"  # Smaller model for evaluation


@dataclass
class DocumentConfig:
    """Document processing configuration"""
    input_dir: str
    output_dir: str
    chunk_size: int = 512
    chunk_overlap: int = 50
    supported_formats: Optional[list] = None
    
    def __post_init__(self):
        if self.supported_formats is None:
            self.supported_formats = [".pdf", ".txt", ".md"]


@dataclass
class HybridSearchConfig:
    """Hybrid search configuration"""
    enabled: bool = True
    bm25_weight: float = 0.5
    semantic_weight: float = 0.5
    top_k_per_method: int = 20


@dataclass
class RerankingConfig:
    """Reranking configuration"""
    enabled: bool = True
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_n: int = 5
    batch_size: int = 32


@dataclass
class RetrievalConfig:
    """Retrieval configuration"""
    top_k: int = 5
    similarity_threshold: float = 0.7
    max_context_tokens: int = 6000
    hybrid_search: Optional[HybridSearchConfig] = None
    reranking: Optional[RerankingConfig] = None
    
    def __post_init__(self):
        if self.hybrid_search is None:
            self.hybrid_search = HybridSearchConfig()
        elif isinstance(self.hybrid_search, dict):
            self.hybrid_search = HybridSearchConfig(**self.hybrid_search)
        if self.reranking is None:
            self.reranking = RerankingConfig()
        elif isinstance(self.reranking, dict):
            self.reranking = RerankingConfig(**self.reranking)


@dataclass
class UIConfig:
    """Web interface configuration"""
    host: str = "127.0.0.1"
    port: int = 7860
    share: bool = False
    title: str = "Local RAG Assistant"
    description: str = "Ask questions based on your local knowledge base"


@dataclass
class EvaluationLLMConfig:
    """Evaluation LLM configuration"""
    model: str = "gemma3:4b"
    temperature: float = 0.0


@dataclass
class ABTestingConfig:
    """A/B testing configuration"""
    enabled: bool = True
    experiments_path: str = "data/evaluation/experiments.json"


@dataclass
class EvaluationConfig:
    """Evaluation configuration"""
    enabled: bool = True
    test_set_path: str = "data/evaluation/test_set.json"
    metrics_history_path: str = "data/evaluation/metrics_history.json"
    metrics: Optional[List[str]] = None
    llm: Optional[EvaluationLLMConfig] = None
    batch_size: int = 10
    ab_testing: Optional[ABTestingConfig] = None
    
    def __post_init__(self):
        if self.metrics is None:
            self.metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        if self.llm is None:
            self.llm = EvaluationLLMConfig()
        elif isinstance(self.llm, dict):
            self.llm = EvaluationLLMConfig(**self.llm)
        if self.ab_testing is None:
            self.ab_testing = ABTestingConfig()
        elif isinstance(self.ab_testing, dict):
            self.ab_testing = ABTestingConfig(**self.ab_testing)


class Settings:
    """Main settings class"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.base_path = Path(__file__).parent.parent.parent  # Go up to project root
        
        # Load environment variables first
        load_env_file(str(self.base_path / ".env"))
        
        self.config_path = config_path or self.base_path / "config" / "config.yaml"
        
        # Load configuration
        self._config = self._load_config()
        
        # Apply environment variable overrides
        self._apply_env_overrides()
        
        # Initialize configuration objects
        self.app = self._config["app"]
        self.llm = ModelConfig(**self._config["models"]["llm"])
        self.embedding = ModelConfig(**self._config["models"]["embedding"])
        self.documents = DocumentConfig(**self._config["documents"])
        self.ocr = self._config["ocr"]
        self.retrieval = RetrievalConfig(**self._config["retrieval"])
        self.vector_store = self._config["vector_store"]
        self.ui = UIConfig(**self._config["ui"])
        self.logging = self._config["logging"]
        
        # Load evaluation config if present
        if "evaluation" in self._config:
            self.evaluation = EvaluationConfig(**self._config["evaluation"])
        else:
            self.evaluation = EvaluationConfig()
        
        # Resolve relative paths
        self._resolve_paths()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML configuration: {e}")
    
    def _apply_env_overrides(self):
        """Apply environment variable overrides to configuration"""
        env_mappings = {
            "TESSERACT_PATH": ("ocr", "tesseract_path"),
            "OLLAMA_HOST": ("models", "llm", "url"),
            "OLLAMA_MODEL": ("models", "llm", "name"),
            "INPUT_DIR": ("documents", "input_dir"),
            "OUTPUT_DIR": ("documents", "output_dir"),
            "VECTOR_STORE_PATH": ("vector_store", "save_path"),
            "WEB_HOST": ("ui", "host"),
            "WEB_PORT": ("ui", "port"),
            "LOG_LEVEL": ("logging", "level"),
            "CHUNK_SIZE": ("documents", "chunk_size"),
            "TOKEN_LIMIT": ("models", "llm", "max_tokens"),
        }
        
        for env_var, config_path in env_mappings.items():
            value = os.getenv(env_var)
            if value is not None:
                self._set_nested_config(config_path, value)
    
    def _set_nested_config(self, path: tuple, value: str):
        """Set a nested configuration value"""
        current = self._config
        for key in path[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]
        
        # Convert value to appropriate type
        final_key = path[-1]
        converted_value: Any
        if final_key in ["port", "chunk_size", "max_tokens", "top_k"]:
            converted_value = int(value)
        elif final_key in ["share", "debug"]:
            converted_value = value.lower() in ("true", "1", "yes", "on")
        elif final_key in ["temperature", "similarity_threshold"]:
            converted_value = float(value)
        else:
            converted_value = value
        
        current[final_key] = converted_value
    
    def _resolve_paths(self):
        """Resolve relative paths to absolute paths"""
        # Document paths
        if not os.path.isabs(self.documents.input_dir):
            self.documents.input_dir = str(self.base_path / self.documents.input_dir)
        if not os.path.isabs(self.documents.output_dir):
            self.documents.output_dir = str(self.base_path / self.documents.output_dir)
        
        # Vector store path
        if not os.path.isabs(self.vector_store["save_path"]):
            self.vector_store["save_path"] = str(self.base_path / self.vector_store["save_path"])
        
        # Log file path
        if not os.path.isabs(self.logging["file"]):
            self.logging["file"] = str(self.base_path / self.logging["file"])
        
        # Evaluation paths
        if not os.path.isabs(self.evaluation.test_set_path):
            self.evaluation.test_set_path = str(self.base_path / self.evaluation.test_set_path)
        if not os.path.isabs(self.evaluation.metrics_history_path):
            self.evaluation.metrics_history_path = str(self.base_path / self.evaluation.metrics_history_path)
        if self.evaluation.ab_testing and not os.path.isabs(self.evaluation.ab_testing.experiments_path):
            self.evaluation.ab_testing.experiments_path = str(self.base_path / self.evaluation.ab_testing.experiments_path)
    
    def create_directories(self):
        """Create necessary directories"""
        dirs_to_create = [
            self.documents.input_dir,
            self.documents.output_dir,
            Path(self.vector_store["save_path"]).parent,
            Path(self.logging["file"]).parent,
            Path(self.evaluation.test_set_path).parent,
            Path(self.evaluation.metrics_history_path).parent,
        ]
        
        if self.evaluation.ab_testing:
            dirs_to_create.append(Path(self.evaluation.ab_testing.experiments_path).parent)
        
        for directory in dirs_to_create:
            Path(directory).mkdir(parents=True, exist_ok=True)
    
    def validate_tesseract(self) -> bool:
        """Validate Tesseract installation"""
        tesseract_path = self.ocr["tesseract_path"]
        return os.path.exists(tesseract_path)


# Global settings instance
settings = Settings()