"""
Document processing module for RAG Pipeline
"""

import os
import re
import fitz  # PyMuPDF
import pytesseract
from pathlib import Path
from typing import List, Dict, Optional
from pdf2image import convert_from_path
from dataclasses import dataclass

from .settings import settings
from .utils import logger_instance, ProgressTracker, SystemUtils

logger = logger_instance.get_logger("DocumentProcessor")


@dataclass
class DocumentChunk:
    """Represents a text chunk with metadata"""
    content: str
    source: str
    chunk_id: int
    metadata: Optional[Dict] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


@dataclass
class ProcessingResult:
    """Result of document processing"""
    success: bool
    message: str
    chunks_created: int = 0
    file_path: Optional[str] = None


class TextCleaner:
    """Utility class for cleaning extracted text"""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean and normalize extracted text"""
        if not text:
            return ""
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove common OCR artifacts
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)\[\]\{\}\"\'\/\@\#\$\%\&\*\+\=\<\>\~\`\|\\\^\_]', '', text)
        
        # Fix common OCR errors
        text = text.replace('|', 'I')
        text = text.replace('0', 'O')  # Only in words, this is basic
        
        # Remove lines that are too short (likely artifacts) - more efficient with generator
        lines = text.split('\n')
        cleaned_lines = [line.strip() for line in lines if len(line.strip()) > 3]
        
        return '\n'.join(cleaned_lines).strip()
    
    @staticmethod
    def is_meaningful_text(text: str, min_words: int = 5) -> bool:
        """Check if text contains meaningful content"""
        if not text or len(text.strip()) < 10:
            return False
        
        words = text.split()
        if len(words) < min_words:
            return False
        
        # Check if text contains too many non-alphabetic characters
        alpha_ratio = sum(1 for c in text if c.isalpha()) / len(text)
        return alpha_ratio > 0.6


class TextChunker:
    """Handles text chunking with overlap"""
    
    def __init__(self, chunk_size: Optional[int] = None, overlap: Optional[int] = None):
        self.chunk_size = chunk_size or settings.documents.chunk_size
        self.overlap = overlap or settings.documents.chunk_overlap
    
    def chunk_text(self, text: str, source: str) -> List[DocumentChunk]:
        """Split text into overlapping chunks"""
        if not text or not TextCleaner.is_meaningful_text(text):
            return []
        
        text = TextCleaner.clean_text(text)
        chunks = []
        start = 0
        chunk_id = 0
        
        while start < len(text):
            chunk = self._create_chunk(text, source, start, chunk_id)
            if chunk:
                chunks.append(chunk)
                chunk_id += 1
            
            # Move to next chunk
            end = min(start + self.chunk_size, len(text))
            start = end - self.overlap if end < len(text) else len(text)
        
        return chunks
    
    def _create_chunk(self, text: str, source: str, start: int, chunk_id: int) -> Optional[DocumentChunk]:
        """Create a single chunk from text at given position"""
        end = start + self.chunk_size
        chunk_text = text[start:end]
        
        # Try to end at a sentence or paragraph boundary
        end = self._find_chunk_boundary(text, start, end, chunk_text)
        chunk_text = text[start:end]
        
        # Only return meaningful chunks
        if not TextCleaner.is_meaningful_text(chunk_text):
            return None
        
        return DocumentChunk(
            content=chunk_text.strip(),
            source=source,
            chunk_id=chunk_id,
            metadata={
                "char_start": start,
                "char_end": end,
                "length": len(chunk_text.strip())
            }
        )
    
    def _find_chunk_boundary(self, text: str, start: int, end: int, chunk_text: str) -> int:
        """Find optimal chunk boundary at sentence or paragraph break"""
        if end >= len(text):
            return end
        
        last_period = chunk_text.rfind('.')
        last_newline = chunk_text.rfind('\n')
        boundary = max(last_period, last_newline)
        
        # Use boundary if it's not too far from the end (at least 70% of chunk size)
        if boundary > start + (self.chunk_size * 0.7):
            return start + boundary + 1
        
        return end


class PDFProcessor:
    """Handles PDF document processing"""
    
    def __init__(self):
        self.text_cleaner = TextCleaner()
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF using multiple methods"""
        logger.info(f"Processing PDF: {pdf_path}")
        
        # First try: Direct text extraction
        text_content = self._extract_direct_text(pdf_path)
        
        # If minimal text found, try OCR
        if len(text_content.strip()) < 100:
            logger.info(f"Minimal text found in {pdf_path}, attempting OCR...")
            ocr_text = self._extract_ocr_text(pdf_path)
            if len(ocr_text.strip()) > len(text_content.strip()):
                text_content = ocr_text
        
        return self.text_cleaner.clean_text(text_content)
    
    def _extract_direct_text(self, pdf_path: str) -> str:
        """Extract text directly from PDF"""
        text_content = ""
        
        try:
            with fitz.open(pdf_path) as doc:
                text_content = self._extract_all_pages(doc)
        except Exception as e:
            logger.error(f"Error opening PDF {pdf_path}: {e}")
        
        return text_content
    
    def _extract_all_pages(self, doc) -> str:
        """Extract text from all pages in document"""
        pages = []
        for page_num in range(len(doc)):
            page_text = self._extract_page_text(doc, page_num)
            if page_text:
                pages.append(f"\n[Page {page_num + 1}]\n{page_text}\n")
        return "".join(pages)
    
    def _extract_page_text(self, doc, page_num: int) -> str:
        """Extract text from a single page"""
        try:
            page = doc[page_num]  # type: ignore
            page_text = page.get_text()  # type: ignore
            return page_text.strip()
        except Exception as e:
            logger.warning(f"Error extracting text from page {page_num + 1}: {e}")
            return ""
    
    def _extract_ocr_text(self, pdf_path: str) -> str:
        """Extract text using OCR"""
        if not settings.validate_tesseract():
            logger.error("Tesseract not found. OCR extraction skipped.")
            return ""
        
        try:
            # Configure pytesseract
            pytesseract.pytesseract.tesseract_cmd = settings.ocr["tesseract_path"]
            
            # Convert PDF to images and process
            images = convert_from_path(pdf_path)
            return self._process_ocr_images(images)
        
        except Exception as e:
            logger.error(f"OCR processing failed for {pdf_path}: {e}")
            return ""
    
    def _process_ocr_images(self, images) -> str:
        """Process OCR on converted images"""
        pages = []
        for page_num, image in enumerate(images):
            page_text = self._extract_ocr_from_image(image, page_num)
            if page_text:
                pages.append(f"\n[Page {page_num + 1} - OCR]\n{page_text}\n")
        return "".join(pages)
    
    def _extract_ocr_from_image(self, image, page_num: int) -> str:
        """Extract OCR text from a single image"""
        try:
            page_text = pytesseract.image_to_string(
                image, 
                lang=settings.ocr["language"]
            )
            return page_text.strip()
        except Exception as e:
            logger.warning(f"OCR failed for page {page_num + 1}: {e}")
            return ""


class DocumentProcessor:
    """Main document processing class"""
    
    def __init__(self):
        self.pdf_processor = PDFProcessor()
        self.text_chunker = TextChunker()
        self.supported_formats = settings.documents.supported_formats or [".pdf", ".txt", ".md"]
    
    def process_single_file(self, file_path: str) -> ProcessingResult:
        """Process a single document file"""
        try:
            # Validate file
            validation_result = self._validate_file(file_path)
            if not validation_result.success:
                return validation_result
            
            file_path_obj = Path(file_path)
            
            # Extract text
            text_content = self._extract_text_content(file_path_obj)
            
            if not text_content or not TextCleaner.is_meaningful_text(text_content):
                return ProcessingResult(
                    success=False,
                    message=f"No meaningful text extracted from {file_path_obj.name}"
                )
            
            # Save and chunk
            return self._save_and_chunk_text(file_path_obj, text_content)
            
        except Exception as e:
            logger.error(f"Error processing {file_path}: {e}")
            return ProcessingResult(
                success=False,
                message=f"Processing error: {str(e)}"
            )
    
    def _validate_file(self, file_path: str) -> ProcessingResult:
        """Validate file exists and is supported format"""
        file_path_obj = Path(file_path)
        
        if not file_path_obj.exists():
            return ProcessingResult(
                success=False,
                message=f"File not found: {file_path}"
            )
        
        if file_path_obj.suffix.lower() not in self.supported_formats:
            return ProcessingResult(
                success=False,
                message=f"Unsupported format: {file_path_obj.suffix}"
            )
        
        return ProcessingResult(success=True, message="File validated")
    
    def _extract_text_content(self, file_path_obj: Path) -> str:
        """Extract text content based on file type"""
        if file_path_obj.suffix.lower() == '.pdf':
            return self.pdf_processor.extract_text_from_pdf(str(file_path_obj))
        else:  # .txt, .md
            with open(file_path_obj, 'r', encoding='utf-8') as f:
                return f.read()
    
    def _save_and_chunk_text(self, file_path_obj: Path, text_content: str) -> ProcessingResult:
        """Save text and create chunks"""
        # Generate output path
        output_path = Path(settings.documents.output_dir) / f"{file_path_obj.stem}.txt"
        
        # Save extracted text
        SystemUtils.ensure_directory(str(output_path.parent))
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(text_content)
        
        # Create chunks
        chunks = self.text_chunker.chunk_text(text_content, str(file_path_obj))
        
        return ProcessingResult(
            success=True,
            message=f"Successfully processed {file_path_obj.name}",
            chunks_created=len(chunks),
            file_path=str(output_path)
        )
    
    def process_directory(self, input_dir: Optional[str] = None) -> Dict[str, ProcessingResult]:
        """Process all supported files in a directory"""
        input_dir = input_dir or settings.documents.input_dir
        
        if not os.path.exists(input_dir):
            logger.error(f"Input directory not found: {input_dir}")
            return {}
        
        # Find all supported files - optimized with single glob pattern
        input_path = Path(input_dir)
        supported_files = [
            f for f in input_path.iterdir() 
            if f.is_file() and f.suffix.lower() in self.supported_formats
        ]
        
        if not supported_files:
            logger.warning(f"No supported files found in {input_dir}")
            return {}
        
        logger.info(f"Found {len(supported_files)} files to process")
        
        # Process files
        results = {}
        progress = ProgressTracker(len(supported_files), "Processing documents")
        output_dir_path = Path(settings.documents.output_dir)
        
        for file_path in supported_files:
            result = self._process_or_skip_file(file_path, output_dir_path)
            results[str(file_path)] = result
            progress.update()
        
        progress.complete()
        self._log_processing_summary(results)
        
        return results
    
    def _process_or_skip_file(self, file_path: Path, output_dir_path: Path) -> ProcessingResult:
        """Process file or return cached result if already processed"""
        output_path = output_dir_path / f"{file_path.stem}.txt"
        
        if output_path.exists():
            logger.info(f"Skipping {file_path.name} (already processed)")
            return ProcessingResult(
                success=True,
                message=f"Already processed: {file_path.name}",
                chunks_created=0,
                file_path=str(output_path)
            )
        
        return self.process_single_file(str(file_path))
    
    def _log_processing_summary(self, results: Dict[str, ProcessingResult]):
        """Log summary of processing results"""
        successful = sum(1 for r in results.values() if r.success)
        total_chunks = sum(r.chunks_created for r in results.values())
        logger.info(f"Processing complete: {successful}/{len(results)} files successful, {total_chunks} chunks created")
    
    def load_processed_documents(self) -> List[DocumentChunk]:
        """Load all processed text documents and create chunks"""
        output_dir = Path(settings.documents.output_dir)
        
        if not output_dir.exists():
            logger.warning(f"Output directory not found: {output_dir}")
            return []
        
        all_chunks = []
        txt_files = list(output_dir.glob("*.txt"))
        
        if not txt_files:
            logger.warning(f"No processed documents found in {output_dir}")
            return []
        
        logger.info(f"Loading {len(txt_files)} processed documents")
        progress = ProgressTracker(len(txt_files), "Loading documents")
        
        for txt_file in txt_files:
            file_chunks = self._load_single_document(txt_file)
            all_chunks.extend(file_chunks)
            progress.update()
        
        progress.complete()
        logger.info(f"Loaded {len(all_chunks)} total chunks from {len(txt_files)} documents")
        
        return all_chunks
    
    def get_unindexed_files(self, indexed_sources: List[str]) -> List[Path]:
        """
        Get list of files that have been processed but not yet indexed
        
        Args:
            indexed_sources: List of source paths currently in the index
            
        Returns:
            List of Path objects for unindexed files
        """
        input_dir = Path(settings.documents.input_dir)
        
        if not input_dir.exists():
            return []
        
        # Get all supported files in input directory - optimized single pass
        supported_files = [
            f for f in input_dir.iterdir() 
            if f.is_file() and f.suffix.lower() in self.supported_formats
        ]
        
        # Convert indexed sources to a set for O(1) lookup
        indexed_set = {str(Path(source)) for source in indexed_sources}
        
        # Find files not in index
        unindexed = [
            file_path for file_path in supported_files 
            if str(file_path) not in indexed_set
        ]
        
        return unindexed
    
    def load_chunks_from_files(self, file_paths: List[Path]) -> List[DocumentChunk]:
        """
        Load chunks from specific files
        
        Args:
            file_paths: List of file paths to load
            
        Returns:
            List of DocumentChunk objects
        """
        all_chunks = []
        
        for file_path in file_paths:
            chunks = self._load_chunks_for_file(file_path)
            all_chunks.extend(chunks)
        
        return all_chunks
    
    def _load_chunks_for_file(self, file_path: Path) -> List[DocumentChunk]:
        """Load chunks for a single file (process if needed)"""
        output_path = Path(settings.documents.output_dir) / f"{file_path.stem}.txt"
        
        # Try loading from already processed file
        if output_path.exists():
            return self._load_from_processed_file(output_path, file_path)
        
        # Process the file first
        return self._process_and_load_file(file_path)
    
    def _load_from_processed_file(self, output_path: Path, source_path: Path) -> List[DocumentChunk]:
        """Load chunks from already processed file"""
        try:
            with open(output_path, 'r', encoding='utf-8') as f:
                text_content = f.read()
            return self.text_chunker.chunk_text(text_content, str(source_path))
        except Exception as e:
            logger.error(f"Error loading processed file {output_path}: {e}")
            return []
    
    def _process_and_load_file(self, file_path: Path) -> List[DocumentChunk]:
        """Process file and load its chunks"""
        result = self.process_single_file(str(file_path))
        if not result.success or not result.file_path:
            return []
        
        try:
            with open(result.file_path, 'r', encoding='utf-8') as f:
                text_content = f.read()
            return self.text_chunker.chunk_text(text_content, str(file_path))
        except Exception as e:
            logger.error(f"Error loading newly processed file: {e}")
            return []
    
    def _load_single_document(self, txt_file: Path) -> List[DocumentChunk]:
        """Load a single processed document and return its chunks"""
        try:
            with open(txt_file, 'r', encoding='utf-8') as f:
                text_content = f.read()
            
            return self.text_chunker.chunk_text(text_content, str(txt_file))
        except Exception as e:
            logger.error(f"Error loading {txt_file}: {e}")
            return []