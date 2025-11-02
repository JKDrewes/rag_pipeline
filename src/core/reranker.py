"""
Reranking service for RAG Pipeline using cross-encoder models
"""

from typing import List, Optional, Tuple
from dataclasses import dataclass
import numpy as np

from .settings import settings
from .utils import logger_instance
from .document_processor import DocumentChunk

logger = logger_instance.get_logger("Reranker")


@dataclass
class RerankResult:
    """Result from reranking"""
    chunk: DocumentChunk
    original_score: float
    rerank_score: float
    rank: int
    original_rank: int


class CrossEncoderReranker:
    """Cross-encoder based reranker for improved relevance scoring"""
    
    def __init__(
        self, 
        model_name: Optional[str] = None,
        top_n: Optional[int] = None,
        batch_size: int = 32
    ):
        self.model_name = model_name or self._get_reranking_model()
        self.top_n = top_n or self._get_top_n()
        self.batch_size = batch_size
        self.model = None
        self.enabled = self._is_enabled()
        
        if self.enabled:
            self._load_model()
    
    def _get_reranking_model(self) -> str:
        """Get reranking model from settings"""
        # Access the raw config dict for reranking settings
        reranking_config = settings._config.get('retrieval', {}).get('reranking', {})
        return reranking_config.get('model', 'cross-encoder/ms-marco-MiniLM-L-6-v2')
    
    def _get_top_n(self) -> int:
        """Get top_n from settings"""
        # Access the raw config dict for reranking settings
        reranking_config = settings._config.get('retrieval', {}).get('reranking', {})
        return reranking_config.get('top_n', 5)
    
    def _is_enabled(self) -> bool:
        """Check if reranking is enabled in settings"""
        # Access the raw config dict for reranking settings
        reranking_config = settings._config.get('retrieval', {}).get('reranking', {})
        return reranking_config.get('enabled', True)
    
    def _load_model(self):
        """Load the cross-encoder model"""
        try:
            logger.info(f"Loading reranking model: {self.model_name}")
            
            # Import here to avoid dependency if not used
            from sentence_transformers import CrossEncoder
            
            self.model = CrossEncoder(self.model_name, max_length=512)
            logger.info(f"Reranking model loaded successfully")
            
        except ImportError:
            logger.warning("CrossEncoder not available. Install sentence-transformers>=2.2.0")
            self.enabled = False
            self.model = None
        except Exception as e:
            logger.error(f"Failed to load reranking model: {e}")
            self.enabled = False
            self.model = None
    
    def rerank(
        self, 
        query: str, 
        results: List[Tuple[DocumentChunk, float, int]]
    ) -> List[RerankResult]:
        """
        Rerank search results using cross-encoder
        
        Args:
            query: The search query
            results: List of (chunk, score, rank) tuples from initial retrieval
            
        Returns:
            List of RerankResult objects, sorted by rerank_score (descending)
        """
        if not self.enabled or not self.model or not results:
            # Return original results if reranking disabled
            return self._convert_to_rerank_results(results)
        
        try:
            # Prepare query-document pairs
            pairs = [(query, result[0].content) for result in results]
            
            logger.info(f"Reranking {len(pairs)} results with cross-encoder")
            
            # Get reranking scores
            rerank_scores = self.model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False
            )
            
            # Create rerank results
            rerank_results = []
            for i, (chunk, original_score, original_rank) in enumerate(results):
                rerank_result = RerankResult(
                    chunk=chunk,
                    original_score=original_score,
                    rerank_score=float(rerank_scores[i]),
                    rank=0,  # Will be set after sorting
                    original_rank=original_rank
                )
                rerank_results.append(rerank_result)
            
            # Sort by rerank score (higher is better for cross-encoder)
            rerank_results.sort(key=lambda x: x.rerank_score, reverse=True)
            
            # Update ranks
            for rank, result in enumerate(rerank_results):
                result.rank = rank
            
            # Take top N
            top_results = rerank_results[:self.top_n]
            
            # Log reranking stats
            if top_results:
                avg_score = sum(r.rerank_score for r in top_results) / len(top_results)
                logger.info(f"Reranking complete. Top {len(top_results)} results, avg score: {avg_score:.3f}")
                
                # Log rank changes
                rank_changes = sum(1 for r in top_results if r.rank != r.original_rank)
                if rank_changes > 0:
                    logger.debug(f"Reranking changed order of {rank_changes}/{len(top_results)} results")
            
            return top_results
            
        except Exception as e:
            logger.error(f"Error during reranking: {e}")
            # Fallback to original results
            return self._convert_to_rerank_results(results)
    
    def _convert_to_rerank_results(
        self, 
        results: List[Tuple[DocumentChunk, float, int]]
    ) -> List[RerankResult]:
        """Convert original results to RerankResult format (no reranking applied)"""
        rerank_results = []
        for chunk, score, rank in results[:self.top_n]:
            rerank_result = RerankResult(
                chunk=chunk,
                original_score=score,
                rerank_score=score,  # Use original score
                rank=rank,
                original_rank=rank
            )
            rerank_results.append(rerank_result)
        return rerank_results
    
    def is_enabled(self) -> bool:
        """Check if reranking is enabled and model is loaded"""
        return self.enabled and self.model is not None
    
    def get_stats(self) -> dict:
        """Get reranker statistics"""
        return {
            "enabled": self.enabled,
            "model": self.model_name if self.enabled else "disabled",
            "top_n": self.top_n,
            "model_loaded": self.model is not None
        }


