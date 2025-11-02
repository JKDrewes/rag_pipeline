"""
Utility functions and logging setup for RAG Pipeline
"""

import os
import sys
import logging
import psutil
import tiktoken
from typing import List, Optional
from pathlib import Path
from logging.handlers import RotatingFileHandler

from .settings import settings


class Logger:
    """Centralized logging configuration"""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
            
        self._initialized = True
        self.logger = logging.getLogger("RAG_Pipeline")
        self._setup_logging()
    
    def _setup_logging(self):
        """Setup logging configuration"""
        # Clear any existing handlers
        self.logger.handlers.clear()
        
        # Set level
        level = getattr(logging, settings.logging["level"].upper())
        self.logger.setLevel(level)
        
        # Create formatter
        formatter = logging.Formatter(settings.logging["format"])
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # File handler with rotation
        try:
            # Ensure log directory exists
            Path(settings.logging["file"]).parent.mkdir(parents=True, exist_ok=True)
            
            file_handler = RotatingFileHandler(
                settings.logging["file"],
                maxBytes=self._parse_size(settings.logging["max_file_size"]),
                backupCount=settings.logging["backup_count"]
            )
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
        except Exception as e:
            self.logger.warning(f"Could not setup file logging: {e}")
    
    def _parse_size(self, size_str: str) -> int:
        """Parse size string like '10MB' to bytes"""
        size_str = size_str.upper()
        if size_str.endswith('KB'):
            return int(size_str[:-2]) * 1024
        elif size_str.endswith('MB'):
            return int(size_str[:-2]) * 1024 * 1024
        elif size_str.endswith('GB'):
            return int(size_str[:-2]) * 1024 * 1024 * 1024
        else:
            return int(size_str)
    
    def get_logger(self, name: Optional[str] = None):
        """Get a logger instance"""
        if name:
            return logging.getLogger(f"RAG_Pipeline.{name}")
        return self.logger


# Initialize global logger
logger_instance = Logger()
logger = logger_instance.get_logger()


class TokenManager:
    """Manages token counting and context trimming"""
    
    def __init__(self, encoding_name: str = "cl100k_base"):
        try:
            self.encoder = tiktoken.get_encoding(encoding_name)
        except Exception as e:
            logger.warning(f"Could not load tiktoken encoder {encoding_name}: {e}")
            self.encoder = None
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        if self.encoder is None:
            # Fallback to approximate token count
            return int(len(text.split()) * 1.3)  # Rough approximation
        
        try:
            return len(self.encoder.encode(text))
        except Exception as e:
            logger.warning(f"Token counting failed: {e}")
            return int(len(text.split()) * 1.3)
    
    def trim_to_token_limit(self, text: str, max_tokens: int) -> str:
        """Trim text to fit within token limit"""
        current_tokens = self.count_tokens(text)
        
        if current_tokens <= max_tokens:
            return text
        
        # Estimate initial character position based on token ratio
        ratio = max_tokens / current_tokens
        estimated_pos = int(len(text) * ratio * 0.95)  # 95% to stay under limit
        
        # Binary search for optimal length (fewer iterations due to better starting point)
        left, right = int(estimated_pos * 0.8), min(len(text), int(estimated_pos * 1.2))
        best_text = ""
        
        while left <= right:
            mid = (left + right) // 2
            candidate = text[:mid]
            tokens = self.count_tokens(candidate)
            
            if tokens <= max_tokens:
                best_text = candidate
                left = mid + 1
            else:
                right = mid - 1
        
        return best_text
    
    def fit_chunks_to_context(
        self, 
        chunks: List[str], 
        question: str, 
        max_tokens: Optional[int] = None
    ) -> List[str]:
        """Select chunks that fit within context window"""
        if max_tokens is None:
            max_tokens = settings.retrieval.max_context_tokens
        
        selected_chunks = []
        total_tokens = self.count_tokens(question)
        
        # Reserve some tokens for the response
        available_tokens = max_tokens - settings.llm.safety_margin - total_tokens
        
        for chunk in chunks:
            chunk_tokens = self.count_tokens(chunk)
            
            if chunk_tokens <= available_tokens:
                selected_chunks.append(chunk)
                available_tokens -= chunk_tokens
                continue
            
            # Chunk doesn't fit, try trimming
            trimmed_chunk = self._try_trimmed_chunk(chunk, available_tokens)
            if trimmed_chunk:
                selected_chunks.append(trimmed_chunk)
            break
        
        return selected_chunks
    
    def _try_trimmed_chunk(self, chunk: str, available_tokens: int) -> Optional[str]:
        """Try to fit a trimmed version of the chunk"""
        trimmed_chunk = self.trim_to_token_limit(chunk, available_tokens)
        
        # Only return if trimmed version is meaningful (>50 tokens)
        if trimmed_chunk and self.count_tokens(trimmed_chunk) > 50:
            return trimmed_chunk
        
        return None


class SystemUtils:
    """System utility functions"""
    
    @staticmethod
    def ensure_directory(directory: str) -> bool:
        """Ensure directory exists"""
        try:
            Path(directory).mkdir(parents=True, exist_ok=True)
            return True
        except Exception as e:
            logger.error(f"Could not create directory {directory}: {e}")
            return False


class ProgressTracker:
    """Simple progress tracking utility"""
    
    def __init__(self, total: int, description: str = "Processing"):
        self.total = total
        self.current = 0
        self.description = description
    
    def update(self, increment: int = 1):
        """Update progress"""
        self.current += increment
        percentage = (self.current / self.total) * 100 if self.total > 0 else 0
        logger.info(f"{self.description}: {self.current}/{self.total} ({percentage:.1f}%)")
    
    def complete(self):
        """Mark as complete"""
        self.current = self.total
        logger.info(f"{self.description}: Completed ({self.total}/{self.total})")


# Global instances
token_manager = TokenManager()
system_utils = SystemUtils()