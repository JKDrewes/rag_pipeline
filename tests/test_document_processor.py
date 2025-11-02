"""
Tests for document processing functionality
"""

import pytest
import os
from pathlib import Path

# Add src to path for testing
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.core.document_processor import DocumentProcessor, TextCleaner, TextChunker, DocumentChunk
from src.core.settings import settings


class TestTextCleaner:
    """Test text cleaning functionality"""
    
    def test_clean_text_basic(self):
        """Test basic text cleaning"""
        dirty_text = "  This   is    a   test  \n\n  with   extra   spaces.  "
        expected = "This is a test with extra spaces."
        
        cleaned = TextCleaner.clean_text(dirty_text)
        assert cleaned == expected
    
    def test_clean_text_empty(self):
        """Test cleaning empty text"""
        assert TextCleaner.clean_text("") == ""
        # Test with None by catching the expected TypeError
        try:
            TextCleaner.clean_text(None)  # type: ignore
            assert False, "Should have raised TypeError"
        except (TypeError, AttributeError):
            pass  # Expected behavior
    
    def test_is_meaningful_text(self):
        """Test meaningful text detection"""
        assert TextCleaner.is_meaningful_text("This is a good sentence with meaning.")
        assert not TextCleaner.is_meaningful_text("a b c")
        assert not TextCleaner.is_meaningful_text("")
        assert not TextCleaner.is_meaningful_text("@#$%^&*()")


class TestTextChunker:
    """Test text chunking functionality"""
    
    def test_chunk_text_basic(self, sample_text):
        """Test basic text chunking"""
        chunker = TextChunker(chunk_size=100, overlap=20)
        chunks = chunker.chunk_text(sample_text, "test_source")
        
        assert len(chunks) > 0
        assert all(isinstance(chunk, DocumentChunk) for chunk in chunks)
        assert all(chunk.source == "test_source" for chunk in chunks)
    
    def test_chunk_text_empty(self):
        """Test chunking empty text"""
        chunker = TextChunker()
        chunks = chunker.chunk_text("", "test_source")
        
        assert len(chunks) == 0
    
    def test_chunk_size_respected(self):
        """Test that chunk size is generally respected"""
        chunker = TextChunker(chunk_size=50, overlap=10)
        long_text = "word " * 100  # 500 characters
        chunks = chunker.chunk_text(long_text, "test_source")
        
        # Most chunks should be close to the target size
        for chunk in chunks[:-1]:  # Exclude last chunk which might be shorter
            assert len(chunk.content) <= chunker.chunk_size + chunker.overlap


class TestDocumentProcessor:
    """Test document processing functionality"""
    
    def test_initialization(self):
        """Test DocumentProcessor initialization"""
        processor = DocumentProcessor()
        
        assert processor is not None
        assert processor.pdf_processor is not None
        assert processor.text_chunker is not None
    
    def test_supported_formats(self):
        """Test supported file formats"""
        processor = DocumentProcessor()
        
        # Should include basic formats
        assert '.pdf' in processor.supported_formats
        assert '.txt' in processor.supported_formats
    
    def test_process_nonexistent_file(self):
        """Test processing a file that doesn't exist"""
        processor = DocumentProcessor()
        result = processor.process_single_file("/nonexistent/file.pdf")
        
        assert not result.success
        assert "not found" in result.message.lower()
    
    def test_process_unsupported_format(self, temp_dir):
        """Test processing an unsupported file format"""
        processor = DocumentProcessor()
        
        # Create a test file with unsupported extension
        test_file = Path(temp_dir) / "test.xyz"
        test_file.write_text("test content")
        
        result = processor.process_single_file(str(test_file))
        
        assert not result.success
        assert "unsupported format" in result.message.lower()
    
    def test_process_text_file(self, temp_dir, sample_text):
        """Test processing a text file"""
        processor = DocumentProcessor()
        
        # Create a test text file
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text(sample_text)
        
        # Mock the output directory (using settings directly)
        original_output_dir = settings.documents.output_dir
        settings.documents.output_dir = temp_dir
        
        result = processor.process_single_file(str(test_file))
        
        # Restore original setting
        settings.documents.output_dir = original_output_dir
        
        assert result.success
        assert result.chunks_created > 0
    
    def test_load_processed_documents_empty_dir(self, temp_dir):
        """Test loading from empty directory"""
        processor = DocumentProcessor()
        
        # Mock empty output directory
        original_output_dir = settings.documents.output_dir
        settings.documents.output_dir = temp_dir
        
        chunks = processor.load_processed_documents()
        
        assert len(chunks) == 0
        
        # Restore original setting
        settings.documents.output_dir = original_output_dir


if __name__ == "__main__":
    pytest.main([__file__])