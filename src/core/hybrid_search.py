"""
Hybrid search combining BM25 and semantic search for RAG Pipeline
"""

from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import numpy as np

from .settings import settings
from .utils import logger_instance
from .document_processor import DocumentChunk

logger = logger_instance.get_logger("HybridSearch")


@dataclass
class HybridSearchResult:
    """Result from hybrid search"""
    chunk: DocumentChunk
    bm25_score: float
    semantic_score: float
    combined_score: float
    rank: int


class BM25Index:
    """BM25 index for keyword-based search"""
    
    def __init__(self):
        self.bm25 = None
        self.chunks: List[DocumentChunk] = []
        self.tokenized_corpus: List[List[str]] = []
    
    def build(self, chunks: List[DocumentChunk]):
        """Build BM25 index from document chunks"""
        try:
            from rank_bm25 import BM25Okapi
            
            logger.info(f"Building BM25 index for {len(chunks)} chunks")
            
            self.chunks = chunks
            
            # Tokenize corpus (simple whitespace tokenization + lowercase)
            self.tokenized_corpus = [
                self._tokenize(chunk.content) 
                for chunk in chunks
            ]
            
            # Build BM25 index
            self.bm25 = BM25Okapi(self.tokenized_corpus)
            
            logger.info("BM25 index built successfully")
            return True
            
        except ImportError:
            logger.error("rank-bm25 not installed. Run: pip install rank-bm25")
            return False
        except Exception as e:
            logger.error(f"Error building BM25 index: {e}")
            return False
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[DocumentChunk, float]]:
        """
        Search using BM25
        
        Returns:
            List of (chunk, score) tuples sorted by score (descending)
        """
        if not self.bm25:
            logger.warning("BM25 index not built")
            return []
        
        try:
            # Tokenize query
            tokenized_query = self._tokenize(query)
            
            # Get BM25 scores
            scores = self.bm25.get_scores(tokenized_query)
            
            # Get top-k indices
            top_indices = np.argsort(scores)[::-1][:top_k]
            
            # Create results
            results = [
                (self.chunks[idx], float(scores[idx]))
                for idx in top_indices
                if scores[idx] > 0  # Only return non-zero scores
            ]
            
            logger.info(f"BM25 search returned {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"Error during BM25 search: {e}")
            return []
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Simple tokenization: lowercase + split on whitespace
        
        For better results, could use:
        - Stemming (Porter stemmer)
        - Lemmatization
        - Stop word removal
        - Custom tokenizers
        """
        return text.lower().split()
    
    def is_ready(self) -> bool:
        """Check if BM25 index is ready"""
        return self.bm25 is not None and len(self.chunks) > 0
    
    @property
    def size(self) -> int:
        """Get number of documents in index"""
        return len(self.chunks)


class HybridSearchEngine:
    """Combines BM25 and semantic search using fusion algorithms"""
    
    def __init__(self):
        self.bm25_index = BM25Index()
        self.enabled = self._is_enabled()
        self.bm25_weight = self._get_bm25_weight()
        self.semantic_weight = self._get_semantic_weight()
        self.top_k_per_method = self._get_top_k_per_method()
    
    def _is_enabled(self) -> bool:
        """Check if hybrid search is enabled"""
        hybrid_config = settings._config.get('retrieval', {}).get('hybrid_search', {})
        return hybrid_config.get('enabled', False)
    
    def _get_bm25_weight(self) -> float:
        """Get BM25 weight from config"""
        hybrid_config = settings._config.get('retrieval', {}).get('hybrid_search', {})
        return hybrid_config.get('bm25_weight', 0.5)
    
    def _get_semantic_weight(self) -> float:
        """Get semantic search weight from config"""
        hybrid_config = settings._config.get('retrieval', {}).get('hybrid_search', {})
        return hybrid_config.get('semantic_weight', 0.5)
    
    def _get_top_k_per_method(self) -> int:
        """Get top-k per method from config"""
        hybrid_config = settings._config.get('retrieval', {}).get('hybrid_search', {})
        return hybrid_config.get('top_k_per_method', 20)
    
    def build_index(self, chunks: List[DocumentChunk]) -> bool:
        """Build BM25 index"""
        if not self.enabled:
            logger.info("Hybrid search disabled, skipping BM25 index build")
            return True
        
        return self.bm25_index.build(chunks)
    
    def search(
        self,
        query: str,
        semantic_results: List[Tuple[DocumentChunk, float]],
        top_k: int = 5
    ) -> List[HybridSearchResult]:
        """
        Perform hybrid search combining BM25 and semantic search results
        
        Args:
            query: Search query
            semantic_results: Results from semantic search (FAISS)
            top_k: Number of final results to return
            
        Returns:
            List of HybridSearchResult sorted by combined score
        """
        if not self.enabled or not self.bm25_index.is_ready():
            # Fallback to semantic-only results
            return self._convert_semantic_results(semantic_results, top_k)
        
        try:
            logger.info(f"Performing hybrid search (BM25 + Semantic)")
            
            # Get BM25 results
            bm25_results = self.bm25_index.search(query, top_k=self.top_k_per_method)
            
            # Combine using Reciprocal Rank Fusion (RRF)
            combined_results = self._reciprocal_rank_fusion(
                semantic_results,
                bm25_results,
                top_k
            )
            
            logger.info(f"Hybrid search returned {len(combined_results)} results")
            return combined_results
            
        except Exception as e:
            logger.error(f"Error in hybrid search: {e}")
            return self._convert_semantic_results(semantic_results, top_k)
    
    def _reciprocal_rank_fusion(
        self,
        semantic_results: List[Tuple[DocumentChunk, float]],
        bm25_results: List[Tuple[DocumentChunk, float]],
        top_k: int,
        k: int = 60
    ) -> List[HybridSearchResult]:
        """
        Combine results using Reciprocal Rank Fusion (RRF)
        
        RRF formula: score = Σ(1 / (k + rank))
        
        This is better than simple score averaging because:
        - Rank-based (robust to different score scales)
        - Gives more weight to top results
        - Simple and effective
        
        Args:
            semantic_results: List of (chunk, score) from semantic search
            bm25_results: List of (chunk, score) from BM25
            top_k: Number of results to return
            k: RRF constant (typically 60)
        """
        # Create dictionaries for quick lookup
        # Use chunk ID as key (source + chunk_id)
        semantic_dict: Dict[Tuple[str, int], Tuple[float, int]] = {}
        for rank, (chunk, score) in enumerate(semantic_results):
            key = (chunk.source, chunk.chunk_id)
            semantic_dict[key] = (score, rank)
        
        bm25_dict: Dict[Tuple[str, int], Tuple[float, int]] = {}
        for rank, (chunk, score) in enumerate(bm25_results):
            key = (chunk.source, chunk.chunk_id)
            bm25_dict[key] = (score, rank)
        
        # Get all unique chunks
        all_chunk_keys = set(semantic_dict.keys()) | set(bm25_dict.keys())
        
        # Calculate RRF scores
        hybrid_results: List[HybridSearchResult] = []
        
        for chunk_key in all_chunk_keys:
            # Get chunk object
            if chunk_key in semantic_dict:
                chunk = semantic_results[semantic_dict[chunk_key][1]][0]
            else:
                chunk = bm25_results[bm25_dict[chunk_key][1]][0]
            
            # Get scores and ranks
            semantic_score = 0.0
            semantic_rank = float('inf')
            if chunk_key in semantic_dict:
                semantic_score, semantic_rank = semantic_dict[chunk_key]
            
            bm25_score = 0.0
            bm25_rank = float('inf')
            if chunk_key in bm25_dict:
                bm25_score, bm25_rank = bm25_dict[chunk_key]
            
            # Calculate RRF score
            rrf_score = 0.0
            if semantic_rank != float('inf'):
                rrf_score += self.semantic_weight / (k + semantic_rank + 1)
            if bm25_rank != float('inf'):
                rrf_score += self.bm25_weight / (k + bm25_rank + 1)
            
            hybrid_result = HybridSearchResult(
                chunk=chunk,
                bm25_score=bm25_score,
                semantic_score=semantic_score,
                combined_score=rrf_score,
                rank=0  # Will be set after sorting
            )
            hybrid_results.append(hybrid_result)
        
        # Sort by combined score (descending)
        hybrid_results.sort(key=lambda x: x.combined_score, reverse=True)
        
        # Update ranks and return top-k
        for rank, result in enumerate(hybrid_results[:top_k]):
            result.rank = rank
        
        return hybrid_results[:top_k]
    
    def _convert_semantic_results(
        self,
        semantic_results: List[Tuple[DocumentChunk, float]],
        top_k: int
    ) -> List[HybridSearchResult]:
        """Convert semantic-only results to HybridSearchResult format"""
        return [
            HybridSearchResult(
                chunk=chunk,
                bm25_score=0.0,
                semantic_score=score,
                combined_score=score,
                rank=rank
            )
            for rank, (chunk, score) in enumerate(semantic_results[:top_k])
        ]
    
    def is_ready(self) -> bool:
        """Check if hybrid search is ready"""
        if not self.enabled:
            return True  # If disabled, it's "ready" (will use semantic only)
        return self.bm25_index.is_ready()
    
    def get_stats(self) -> Dict:
        """Get hybrid search statistics"""
        return {
            "enabled": self.enabled,
            "bm25_ready": self.bm25_index.is_ready(),
            "bm25_documents": self.bm25_index.size,
            "bm25_weight": self.bm25_weight,
            "semantic_weight": self.semantic_weight,
            "fusion_method": "Reciprocal Rank Fusion (RRF)"
        }
