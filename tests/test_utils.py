"""
Tests for utility functions
"""

import pytest
from pathlib import Path
import sys

# Add src to path for testing
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.core.utils import TokenManager, SystemUtils


class TestTokenManager:
    """Test token management functionality"""
    
    def test_count_tokens_basic(self):
        """Test basic token counting"""
        manager = TokenManager()
        
        # Test with simple text
        text = "Hello world, this is a test."
        token_count = manager.count_tokens(text)
        
        assert isinstance(token_count, int)
        assert token_count > 0
    
    def test_count_tokens_empty(self):
        """Test token counting with empty text"""
        manager = TokenManager()
        
        assert manager.count_tokens("") == 0
    
    def test_trim_to_token_limit(self):
        """Test text trimming to token limit"""
        manager = TokenManager()
        
        # Create text that's longer than limit
        long_text = "word " * 1000  # Should be well over any reasonable limit
        limit = 50
        
        trimmed = manager.trim_to_token_limit(long_text, limit)
        trimmed_tokens = manager.count_tokens(trimmed)
        
        assert trimmed_tokens <= limit
        assert len(trimmed) < len(long_text)
    
    def test_fit_chunks_to_context(self):
        """Test fitting chunks to context window"""
        manager = TokenManager()
        
        chunks = [
            "This is the first chunk of text.",
            "This is the second chunk of text.",
            "This is the third chunk of text.",
            "This is the fourth chunk of text."
        ]
        
        question = "What is this about?"
        max_tokens = 100
        
        fitted_chunks = manager.fit_chunks_to_context(chunks, question, max_tokens)
        
        assert len(fitted_chunks) <= len(chunks)
        assert all(isinstance(chunk, str) for chunk in fitted_chunks)


class TestSystemUtils:
    """Test system utility functions"""
    
    def test_get_system_info(self):
        """Test getting system information"""
        info = SystemUtils.get_system_info()
        
        assert isinstance(info, dict)
        # Should have at least some basic info
        assert len(info) > 0
    
    def test_validate_file_path_existing(self):
        """Test file path validation with existing file"""
        # Test with this test file itself
        test_file = __file__
        
        assert SystemUtils.validate_file_path(test_file, must_exist=True)
    
    def test_validate_file_path_nonexisting(self):
        """Test file path validation with non-existing file"""
        fake_file = "/nonexistent/path/file.txt"
        
        assert not SystemUtils.validate_file_path(fake_file, must_exist=True)
    
    def test_ensure_directory(self, temp_dir):
        """Test directory creation"""
        test_dir = Path(temp_dir) / "new_directory"
        
        # Directory shouldn't exist initially
        assert not test_dir.exists()
        
        # Ensure directory should create it
        success = SystemUtils.ensure_directory(str(test_dir))
        
        assert success
        assert test_dir.exists()
        assert test_dir.is_dir()


if __name__ == "__main__":
    pytest.main([__file__])