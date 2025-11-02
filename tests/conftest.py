"""
Test configuration and settings
"""

import pytest
import tempfile
import os
from pathlib import Path

# Test configuration for pytest
pytest_plugins = []

# Test data directory
TEST_DATA_DIR = Path(__file__).parent / "test_data"

@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield tmp_dir

@pytest.fixture
def sample_text():
    """Sample text for testing"""
    return """
    This is a sample document for testing purposes.
    It contains multiple sentences and paragraphs.
    
    The document discusses various topics related to machine learning
    and artificial intelligence. It provides examples of how these
    technologies can be applied in real-world scenarios.
    
    The text is designed to be used in unit tests for document
    processing and text chunking functionality.
    """

@pytest.fixture
def sample_config():
    """Sample configuration for testing"""
    return {
        "app": {
            "name": "Test RAG Pipeline",
            "version": "1.0.0",
            "debug": True
        },
        "models": {
            "llm": {
                "name": "test_model",
                "max_tokens": 2048,
                "default_temperature": 0.3
            },
            "embedding": {
                "name": "all-MiniLM-L6-v2",
                "device": "cpu"
            }
        },
        "documents": {
            "input_dir": "test_pdfs",
            "output_dir": "test_documents",
            "chunk_size": 256,
            "chunk_overlap": 25
        },
        "retrieval": {
            "top_k": 3,
            "max_context_tokens": 1000
        }
    }