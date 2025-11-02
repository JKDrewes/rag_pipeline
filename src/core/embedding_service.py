"""
Embedding service module for RAG Pipeline
"""

import os
import pickle
import numpy as np
import faiss
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from sentence_transformers import SentenceTransformer
from dataclasses import dataclass

from .settings import settings
from .utils import logger_instance, ProgressTracker, SystemUtils
from .document_processor import DocumentChunk
from .hybrid_search import HybridSearchEngine

logger = logger_instance.get_logger("EmbeddingService")


@dataclass
class SearchResult:
    """Represents a search result with metadata"""
    chunk: DocumentChunk
    score: float
    rank: int


@dataclass
class IndexMetadata:
    """Metadata for the vector index"""
    total_chunks: int
    embedding_model: str
    dimension: int
    index_type: str
    created_at: str
    last_updated: str


class EmbeddingModel:
    """Wrapper for sentence transformer embedding model"""
    
    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        self.model_name = model_name or settings.embedding.name
        self.device = device or settings.embedding.device
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the embedding model"""
        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name, device=self.device)
            logger.info(f"Model loaded successfully on device: {self.device}")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise
    
    def encode(self, texts: List[str], batch_size: int = 32, show_progress: bool = True) -> np.ndarray:
        """Encode texts to embeddings"""
        if not self.model:
            raise RuntimeError("Model not loaded")
        
        try:
            if show_progress:
                logger.info(f"Encoding {len(texts)} texts...")
            
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True
            )
            
            return embeddings.astype(np.float32)
        
        except Exception as e:
            logger.error(f"Error encoding texts: {e}")
            raise
    
    def encode_single(self, text: str) -> np.ndarray:
        """Encode a single text"""
        return self.encode([text], show_progress=False)[0]
    
    @property
    def dimension(self) -> int:
        """Get embedding dimension"""
        if not self.model:
            return 0
        dim = self.model.get_sentence_embedding_dimension()
        return dim if dim is not None else 0


class VectorStore:
    """FAISS-based vector store for embeddings"""
    
    def __init__(self, dimension: Optional[int] = None, index_type: str = "flat"):
        self.dimension = dimension
        self.index_type = index_type
        self.index = None
        self.chunks = []
        self.metadata = None
        
        if dimension:
            self._create_index()
    
    def _create_index(self):
        """Create FAISS index"""
        try:
            if self.index_type.lower() == "flat":
                self.index = faiss.IndexFlatL2(self.dimension)
            elif self.index_type.lower() == "ivf":
                # For larger datasets, use IVF index
                quantizer = faiss.IndexFlatL2(self.dimension)
                self.index = faiss.IndexIVFFlat(quantizer, self.dimension, 100)
            else:
                logger.warning(f"Unknown index type: {self.index_type}, using flat index")
                self.index = faiss.IndexFlatL2(self.dimension)
            
            logger.info(f"Created {self.index_type} FAISS index with dimension {self.dimension}")
            
        except Exception as e:
            logger.error(f"Failed to create FAISS index: {e}")
            raise
    
    def add_vectors(self, embeddings: np.ndarray, chunks: List[DocumentChunk]):
        """Add vectors to the index"""
        if not self.index:
            raise RuntimeError("Index not initialized")
        
        if len(embeddings) != len(chunks):
            raise ValueError("Number of embeddings must match number of chunks")
        
        try:
            # Normalize embeddings for better similarity search
            embeddings = embeddings.astype(np.float32)
            faiss.normalize_L2(embeddings)
            
            # Add to index
            self.index.add(embeddings)  # type: ignore
            self.chunks.extend(chunks)
            
            logger.info(f"Added {len(embeddings)} vectors to index. Total: {self.index.ntotal}")
            
        except Exception as e:
            logger.error(f"Error adding vectors to index: {e}")
            raise
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[SearchResult]:
        """Search for similar vectors"""
        if not self.index or self.index.ntotal == 0:
            logger.warning("Index is empty or not initialized")
            return []
        
        try:
            # Normalize query embedding
            query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
            faiss.normalize_L2(query_embedding)
            
            # Search
            k = min(top_k, self.index.ntotal)
            scores, indices = self.index.search(query_embedding, k)  # type: ignore
            
            # Create results
            results = []
            for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx >= 0 and idx < len(self.chunks):  # Valid index
                    result = SearchResult(
                        chunk=self.chunks[idx],
                        score=float(score),
                        rank=rank
                    )
                    results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"Error searching index: {e}")
            return []
    
    def save(self, save_path: str):
        """Save the vector store to disk"""
        try:
            save_path_obj = Path(save_path)
            save_path_obj.parent.mkdir(parents=True, exist_ok=True)
            
            # Save FAISS index
            index_path = save_path_obj / "index.faiss"
            faiss.write_index(self.index, str(index_path))
            
            # Save chunks and metadata
            data = {
                'chunks': self.chunks,
                'metadata': self.metadata,
                'dimension': self.dimension,
                'index_type': self.index_type
            }
            
            with open(save_path_obj / "data.pkl", 'wb') as f:
                pickle.dump(data, f)
            
            logger.info(f"Vector store saved to {save_path}")
            
        except Exception as e:
            logger.error(f"Error saving vector store: {e}")
            raise
    
    def load(self, load_path: str) -> bool:
        """Load vector store from disk"""
        try:
            load_path_obj = Path(load_path)
            
            if not load_path_obj.exists():
                logger.warning(f"Vector store path does not exist: {load_path}")
                return False
            
            # Load FAISS index
            index_path = load_path_obj / "index.faiss"
            if not index_path.exists():
                logger.warning(f"Index file not found: {index_path}")
                return False
            
            self.index = faiss.read_index(str(index_path))
            
            # Load chunks and metadata
            data_path = load_path_obj / "data.pkl"
            if not data_path.exists():
                logger.warning(f"Data file not found: {data_path}")
                return False
            
            with open(data_path, 'rb') as f:
                data = pickle.load(f)
            
            self.chunks = data['chunks']
            self.metadata = data.get('metadata')
            self.dimension = data['dimension']
            self.index_type = data['index_type']
            
            logger.info(f"Vector store loaded from {load_path} with {len(self.chunks)} chunks")
            return True
            
        except Exception as e:
            logger.error(f"Error loading vector store: {e}")
            return False
    
    @property
    def size(self) -> int:
        """Get the number of vectors in the store"""
        return self.index.ntotal if self.index else 0


class EmbeddingService:
    """Main embedding service class"""
    
    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        self.embedding_model = EmbeddingModel(model_name, device)
        self.vector_store = None
        self.save_path = Path(settings.vector_store["save_path"])
        self.hybrid_search = HybridSearchEngine()
    
    def build_index(self, chunks: List[DocumentChunk], batch_size: int = 32, save: bool = True) -> bool:
        """Build vector index from document chunks"""
        if not chunks:
            logger.error("No chunks provided for indexing")
            return False
        
        try:
            logger.info(f"Building vector index for {len(chunks)} chunks")
            
            # Extract text content
            texts = [chunk.content for chunk in chunks]
            
            # Generate embeddings
            progress = ProgressTracker(len(texts), "Generating embeddings")
            embeddings = self.embedding_model.encode(texts, batch_size=batch_size)
            progress.complete()
            
            # Create vector store
            self.vector_store = VectorStore(
                dimension=self.embedding_model.dimension,
                index_type=settings.vector_store["index_type"]
            )
            
            # Add vectors
            progress = ProgressTracker(len(embeddings), "Building index")
            self.vector_store.add_vectors(embeddings, chunks)
            progress.complete()
            
            # Update metadata
            from datetime import datetime
            self.vector_store.metadata = IndexMetadata(
                total_chunks=len(chunks),
                embedding_model=self.embedding_model.model_name,
                dimension=self.embedding_model.dimension,
                index_type=settings.vector_store["index_type"],
                created_at=datetime.now().isoformat(),
                last_updated=datetime.now().isoformat()
            )
            
            # Build BM25 index for hybrid search
            if self.hybrid_search.enabled:
                logger.info("Building BM25 index for hybrid search...")
                self.hybrid_search.build_index(chunks)
            
            # Save if requested
            if save:
                self.save_index()
            
            logger.info(f"Vector index built successfully with {len(chunks)} chunks")
            return True
            
        except Exception as e:
            logger.error(f"Error building vector index: {e}")
            return False
    
    def load_index(self) -> bool:
        """Load existing vector index"""
        if not self.save_path.exists():
            logger.info(f"No existing index found at {self.save_path}")
            return False
        
        try:
            self.vector_store = VectorStore()
            success = self.vector_store.load(str(self.save_path))
            
            if success:
                logger.info(f"Loaded existing index with {self.vector_store.size} vectors")
            
            return success
            
        except Exception as e:
            logger.error(f"Error loading vector index: {e}")
            return False
    
    def save_index(self):
        """Save vector index to disk"""
        if not self.vector_store:
            logger.warning("No vector store to save")
            return
        
        try:
            self.vector_store.save(str(self.save_path))
            logger.info(f"Vector index saved to {self.save_path}")
        except Exception as e:
            logger.error(f"Error saving vector index: {e}")
    
    def add_documents_incremental(
        self, 
        new_chunks: List[DocumentChunk], 
        batch_size: int = 32,
        save: bool = True
    ) -> bool:
        """
        Add new documents to existing index incrementally (without rebuilding)
        
        Args:
            new_chunks: List of new document chunks to add
            batch_size: Batch size for embedding generation
            save: Whether to save the updated index
            
        Returns:
            True if successful, False otherwise
        """
        if not new_chunks:
            logger.warning("No new chunks provided for incremental indexing")
            return False
        
        try:
            # Check if index exists, if not, build from scratch
            if not self.vector_store or self.vector_store.size == 0:
                logger.info("No existing index found, building new index")
                return self.build_index(new_chunks, batch_size=batch_size, save=save)
            
            # Filter out chunks that already exist (by source + chunk_id)
            existing_chunks_set = {
                (chunk.source, chunk.chunk_id) 
                for chunk in self.vector_store.chunks
            }
            
            unique_new_chunks = [
                chunk for chunk in new_chunks 
                if (chunk.source, chunk.chunk_id) not in existing_chunks_set
            ]
            
            if not unique_new_chunks:
                logger.info("All provided chunks already exist in index")
                return True
            
            logger.info(f"Adding {len(unique_new_chunks)} new chunks to existing index of {self.vector_store.size}")
            
            # Generate embeddings for new chunks
            texts = [chunk.content for chunk in unique_new_chunks]
            progress = ProgressTracker(len(texts), "Generating embeddings")
            embeddings = self.embedding_model.encode(texts, batch_size=batch_size)
            progress.complete()
            
            # Add to existing index
            progress = ProgressTracker(len(embeddings), "Adding to index")
            self.vector_store.add_vectors(embeddings, unique_new_chunks)
            progress.complete()
            
            # Update BM25 index incrementally
            if self.hybrid_search.enabled:
                logger.info("Updating BM25 index...")
                # Rebuild BM25 with all chunks (fast operation)
                self.hybrid_search.build_index(self.vector_store.chunks)
            
            # Update metadata
            from datetime import datetime
            if self.vector_store.metadata:
                self.vector_store.metadata.total_chunks = len(self.vector_store.chunks)
                self.vector_store.metadata.last_updated = datetime.now().isoformat()
            
            # Save if requested
            if save:
                self.save_index()
            
            logger.info(f"Incremental indexing complete. Index now has {self.vector_store.size} vectors")
            return True
            
        except Exception as e:
            logger.error(f"Error during incremental indexing: {e}")
            return False
    
    def remove_document(self, source_path: str, save: bool = True) -> bool:
        """
        Remove all chunks from a specific document
        Note: FAISS doesn't support true deletion, so this rebuilds the index without the document
        
        Args:
            source_path: Path to the document to remove
            save: Whether to save the updated index
            
        Returns:
            True if successful, False otherwise
        """
        if not self.vector_store or self.vector_store.size == 0:
            logger.warning("No index loaded, nothing to remove")
            return False
        
        try:
            # Filter out chunks from the specified source
            remaining_chunks = [
                chunk for chunk in self.vector_store.chunks 
                if chunk.source != source_path
            ]
            
            removed_count = len(self.vector_store.chunks) - len(remaining_chunks)
            
            if removed_count == 0:
                logger.info(f"No chunks found for document: {source_path}")
                return True
            
            logger.info(f"Removing {removed_count} chunks from document: {Path(source_path).name}")
            
            # Rebuild index without the removed document
            return self.build_index(remaining_chunks, save=save)
            
        except Exception as e:
            logger.error(f"Error removing document: {e}")
            return False
    
    def get_indexed_documents(self) -> List[str]:
        """Get list of all documents currently in the index"""
        if not self.vector_store or not self.vector_store.chunks:
            return []
        
        # Use dict for O(1) deduplication
        docs_dict = {}
        for chunk in self.vector_store.chunks:
            docs_dict[chunk.source] = True
        
        return sorted(docs_dict.keys())
    
    def search(
        self, 
        query: str, 
        top_k: Optional[int] = None, 
        min_score: Optional[float] = None,
        use_hybrid: Optional[bool] = None
    ) -> List[SearchResult]:
        """
        Search for similar documents
        
        Args:
            query: Search query
            top_k: Number of results to return
            min_score: Minimum similarity score
            use_hybrid: Use hybrid search (BM25 + semantic). If None, uses config setting
            
        Returns:
            List of SearchResult objects
        """
        if not self.vector_store or self.vector_store.size == 0:
            logger.warning("Vector store is empty or not loaded")
            return []
        
        top_k = top_k or settings.retrieval.top_k
        min_score = min_score or settings.retrieval.similarity_threshold
        
        # Determine if hybrid search should be used
        use_hybrid_search = use_hybrid if use_hybrid is not None else self.hybrid_search.enabled
        
        try:
            # Encode query
            query_embedding = self.embedding_model.encode_single(query)
            
            # Semantic search (FAISS)
            search_top_k = self.hybrid_search.top_k_per_method if use_hybrid_search else top_k
            semantic_results = self.vector_store.search(query_embedding, search_top_k)
            
            # If hybrid search enabled, combine with BM25
            if use_hybrid_search and self.hybrid_search.is_ready():
                # Convert SearchResult to (chunk, score) tuples
                semantic_tuples = [(r.chunk, r.score) for r in semantic_results]
                
                # Perform hybrid search
                hybrid_results = self.hybrid_search.search(query, semantic_tuples, top_k)
                
                # Convert back to SearchResult format
                results = [
                    SearchResult(
                        chunk=hr.chunk,
                        score=hr.combined_score,
                        rank=hr.rank
                    )
                    for hr in hybrid_results
                ]
                
                logger.info(f"Hybrid search returned {len(results)} results")
                return results
            
            else:
                # Semantic-only search
                results = semantic_results[:top_k]
                
                # Filter by minimum score (for L2 distance, lower is better)
                filtered_results = [r for r in results if r.score <= (2.0 - min_score)]
                
                logger.info(f"Semantic search returned {len(filtered_results)} results")
                return filtered_results
            
        except Exception as e:
            logger.error(f"Error searching for query: {e}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the embedding service"""
        if not self.vector_store:
            return {"status": "not_initialized"}
        
        stats = {
            "status": "ready",
            "total_vectors": self.vector_store.size,
            "embedding_model": self.embedding_model.model_name,
            "dimension": self.embedding_model.dimension,
            "index_type": self.vector_store.index_type,
            "device": self.embedding_model.device,
            "hybrid_search": self.hybrid_search.get_stats()
        }
        
        if self.vector_store.metadata:
            stats.update({
                "created_at": self.vector_store.metadata.created_at,
                "last_updated": self.vector_store.metadata.last_updated
            })
        
        return stats
    
    def is_ready(self) -> bool:
        """Check if the embedding service is ready"""
        return (
            self.embedding_model.model is not None and 
            self.vector_store is not None and 
            self.vector_store.size > 0
        )