"""
RAG Engine - Core retrieval-augmented generation logic
"""

import requests
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime

from .settings import settings
from .utils import logger_instance, token_manager
from .document_processor import DocumentChunk
from .embedding_service import EmbeddingService, SearchResult
from .reranker import CrossEncoderReranker

logger = logger_instance.get_logger("RAGEngine")


@dataclass
class Citation:
    """Detailed citation information"""
    source_file: str
    chunk_id: int
    excerpt: str  # First 100 chars of chunk
    page_info: Optional[str] = None
    score: float = 0.0


@dataclass
class RAGResponse:
    """Response from RAG system"""
    answer: str
    sources: List[str]
    context_chunks: List[DocumentChunk]
    citations: List[Citation]
    metadata: Dict[str, Any]
    success: bool = True
    error_message: str = ""


@dataclass
class QueryContext:
    """Context for query processing"""
    query: str
    retrieved_chunks: List[DocumentChunk]
    context_text: str
    token_count: int
    temperature: float


class PromptTemplate:
    """Manages prompt templates for different types of queries"""
    
    SYSTEM_PROMPT = """You are a helpful and knowledgeable assistant. Your role is to provide accurate, informative, and well-structured answers based on the provided context.

Guidelines:
- Use ONLY the information provided in the context to answer questions
- If the context doesn't contain sufficient information, clearly state this limitation
- Provide specific citations when referencing information from the context
- Structure your response with clear headings and bullet points when appropriate
- Be concise but thorough - aim for comprehensive answers within reasonable length
- If asked about sources, refer to the document names mentioned in the context"""

    @staticmethod
    def create_rag_prompt(context: str, question: str) -> str:
        """Create RAG prompt with context and question"""
        return f"""Context Information:
{context}

Question: {question}

Please provide a detailed answer based on the context above. If the context doesn't contain enough information to fully answer the question, please state what information is missing."""

    @staticmethod
    def create_summary_prompt(text: str) -> str:
        """Create prompt for summarization"""
        return f"""Please provide a concise summary of the following text:

{text}

Summary:"""

    @staticmethod
    def create_follow_up_prompt(previous_context: str, question: str) -> str:
        """Create prompt for follow-up questions"""
        return f"""Previous Context:
{previous_context}

Follow-up Question: {question}

Please answer the follow-up question considering both the previous context and any new information needed."""


class LLMClient:
    """Client for interacting with Ollama LLM"""
    
    def __init__(self):
        self.base_url = settings.llm.url
        self.model = settings.llm.name
        self.timeout = settings.llm.timeout
        self.default_temperature = settings.llm.default_temperature
    
    def generate_response(
        self, 
        prompt: str, 
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
        stream: bool = False
    ) -> Dict[str, Any]:
        """Generate response from LLM (non-streaming)"""
        temperature = temperature or self.default_temperature
        
        try:
            # Prepare the full prompt
            if system_prompt:
                full_prompt = f"{system_prompt}\n\n{prompt}"
            else:
                full_prompt = prompt
            
            # Prepare payload
            payload = {
                "model": self.model,
                "prompt": full_prompt,
                "stream": stream,
                "options": {
                    "temperature": temperature,
                }
            }
            
            # Add max_tokens if specified
            if max_tokens:
                payload["options"]["num_predict"] = max_tokens
            
            logger.info(f"Sending request to LLM (temp={temperature}, stream={stream})")
            
            # Make request
            response = requests.post(
                self.base_url,
                json=payload,
                timeout=self.timeout,
                stream=stream
            )
            
            if response.status_code != 200:
                error_msg = f"LLM API error ({response.status_code}): {response.text}"
                logger.error(error_msg)
                return {
                    "success": False,
                    "error": error_msg,
                    "response": ""
                }
            
            # For non-streaming, parse JSON response
            if not stream:
                result = response.json()
                
                return {
                    "success": True,
                    "response": result.get("response", "").strip(),
                    "model": result.get("model", self.model),
                    "total_duration": result.get("total_duration", 0),
                    "load_duration": result.get("load_duration", 0),
                    "prompt_eval_count": result.get("prompt_eval_count", 0),
                    "eval_count": result.get("eval_count", 0),
                }
            else:
                # For streaming, return the response object
                return {
                    "success": True,
                    "stream": response,
                    "response": ""
                }
            
        except requests.exceptions.Timeout:
            error_msg = f"LLM request timed out after {self.timeout} seconds"
            logger.error(error_msg)
            return {"success": False, "error": error_msg, "response": ""}
        
        except requests.exceptions.ConnectionError:
            error_msg = "Could not connect to LLM service. Is Ollama running?"
            logger.error(error_msg)
            return {"success": False, "error": error_msg, "response": ""}
        
        except Exception as e:
            error_msg = f"Unexpected error calling LLM: {str(e)}"
            logger.error(error_msg)
            return {"success": False, "error": error_msg, "response": ""}
    
    def generate_response_stream(
        self, 
        prompt: str, 
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None
    ):
        """Generate streaming response from LLM - yields text chunks"""
        result = self.generate_response(
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            stream=True
        )
        
        if not result["success"]:
            yield result["error"]
            return
        
        try:
            import json
            response_stream = result["stream"]
            
            for line in response_stream.iter_lines():
                if line:
                    chunk = json.loads(line)
                    if "response" in chunk:
                        yield chunk["response"]
                    
                    # Check if done
                    if chunk.get("done", False):
                        break
        
        except Exception as e:
            logger.error(f"Error in streaming response: {e}")
            yield f"\n\n[Error: {str(e)}]"
    
    def is_available(self) -> bool:
        """Check if LLM service is available"""
        try:
            # Simple health check
            response = requests.get(
                self.base_url.replace("/api/generate", "/api/tags"),
                timeout=5
            )
            return response.status_code == 200
        except:
            return False


class ContextOptimizer:
    """Optimizes context for better RAG performance"""
    
    def __init__(self):
        self.token_manager = token_manager
    
    def optimize_chunks(
        self, 
        chunks: List[SearchResult], 
        query: str, 
        max_tokens: Optional[int] = None
    ) -> Tuple[List[DocumentChunk], str]:
        """Optimize and combine chunks for context"""
        max_tokens = max_tokens or settings.retrieval.max_context_tokens
        
        if not chunks:
            return [], ""
        
        # Extract chunks and remove duplicates (O(n) with dict)
        seen_hashes = {}
        unique_chunks = []
        for result in chunks:
            chunk = result.chunk
            content_hash = hash(chunk.content.strip())
            if content_hash not in seen_hashes:
                seen_hashes[content_hash] = True
                unique_chunks.append(chunk)
        
        # Fit chunks to token limit
        fitted_chunks = self.token_manager.fit_chunks_to_context(
            [chunk.content for chunk in unique_chunks],
            query,
            max_tokens
        )
        
        # Reconstruct chunks with metadata
        final_chunks = unique_chunks[:len(fitted_chunks)]
        
        # Create context text with source information
        context_parts = []
        for chunk, content in zip(final_chunks, fitted_chunks):
            source_info = f"[Source: {Path(chunk.source).stem}]"
            context_parts.append(f"{source_info}\n{content}\n")
        
        context_text = "\n".join(context_parts)
        
        logger.info(f"Optimized context: {len(final_chunks)} chunks, {self.token_manager.count_tokens(context_text)} tokens")
        
        return final_chunks, context_text
    
class QueryCache:
    """Simple cache for query responses using OrderedDict for O(1) operations"""
    
    def __init__(self, max_size: int = 100):
        from collections import OrderedDict
        self.cache: OrderedDict[str, RAGResponse] = OrderedDict()
        self.max_size = max_size
    
    def _normalize_key(self, query: str, temperature: float, top_k: int) -> str:
        """Create cache key from query parameters"""
        return f"{query.strip().lower()}|{temperature}|{top_k}"
    
    def get(self, query: str, temperature: float, top_k: int) -> Optional[RAGResponse]:
        """Get cached response"""
        key = self._normalize_key(query, temperature, top_k)
        
        if key in self.cache:
            # Move to end (most recently used) - O(1) with OrderedDict
            self.cache.move_to_end(key)
            logger.info(f"Cache hit for query: {query[:50]}...")
            return self.cache[key]
        
        return None
    
    def set(self, query: str, temperature: float, top_k: int, response: RAGResponse):
        """Cache a response"""
        key = self._normalize_key(query, temperature, top_k)
        
        # If key exists, move to end; otherwise add it
        if key in self.cache:
            self.cache.move_to_end(key)
        else:
            # Evict oldest if cache is full - O(1) with OrderedDict
            if len(self.cache) >= self.max_size:
                self.cache.popitem(last=False)  # Remove oldest (first) item
            self.cache[key] = response
        
        logger.debug(f"Cached response for query: {query[:50]}...")
    
    def clear(self):
        """Clear the cache"""
        self.cache.clear()
        logger.info("Query cache cleared")
    
    @property
    def size(self) -> int:
        """Get current cache size"""
        return len(self.cache)


class RAGEngine:
    """Main RAG Engine class"""
    
    def __init__(self, embedding_service: Optional[EmbeddingService] = None):
        self.embedding_service = embedding_service or EmbeddingService()
        self.llm_client = LLMClient()
        self.context_optimizer = ContextOptimizer()
        self.prompt_template = PromptTemplate()
        self.reranker = CrossEncoderReranker()
        
        # Query history for context
        self.query_history: List[QueryContext] = []
        self.max_history = 5
        
        # Query cache
        self.query_cache = QueryCache(max_size=100)
    
    def initialize(self) -> bool:
        """Initialize the RAG engine"""
        try:
            # Check if embedding service is ready
            if not self.embedding_service.is_ready():
                logger.info("Embedding service not ready, attempting to load index...")
                if not self.embedding_service.load_index():
                    logger.warning("No existing index found, will need to build one")
                    return False
            
            # Check LLM availability
            if not self.llm_client.is_available():
                logger.error("LLM service is not available")
                return False
            
            logger.info("RAG engine initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing RAG engine: {e}")
            return False
    
    def query(
        self, 
        question: str, 
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        use_history: bool = False,
        use_cache: bool = True
    ) -> RAGResponse:
        """Process a query and generate response"""
        # Early validation
        validation_response = self._validate_query(question)
        if not validation_response.success:
            return validation_response
        
        try:
            temperature = temperature or settings.llm.default_temperature
            top_k = top_k or settings.retrieval.top_k
            
            # Check cache first
            if use_cache:
                cached_response = self.query_cache.get(question, temperature, top_k)
                if cached_response:
                    return cached_response
            
            start_time = datetime.now()
            logger.info(f"Processing query: {question[:100]}...")
            
            # Retrieve initial results (get more for reranking)
            initial_top_k = top_k * 3 if self.reranker.is_enabled() else top_k
            search_results = self.embedding_service.search(question, top_k=initial_top_k)
            if not search_results:
                return self._create_no_results_response()
            
            # Apply reranking if enabled
            if self.reranker.is_enabled():
                search_results = self._apply_reranking(question, search_results)
            
            # Process context and generate response
            context_chunks, context_text = self.context_optimizer.optimize_chunks(
                search_results, question
            )
            
            # Generate LLM response
            llm_response = self._generate_llm_response(context_text, question, temperature)
            if not llm_response["success"]:
                return self._create_llm_error_response(llm_response, context_chunks)
            
            # Build final response
            response = self._build_final_response(
                llm_response, context_chunks, search_results, 
                question, start_time, temperature, context_text, use_history
            )
            
            # Cache the response
            if use_cache:
                self.query_cache.set(question, temperature, top_k, response)
            
            return response
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return RAGResponse(
                answer="I encountered an error while processing your question. Please try again.",
                sources=[],
                context_chunks=[],
                citations=[],
                metadata={"error": str(e)},
                success=False,
                error_message=str(e)
            )
    
    def _validate_query(self, question: str) -> RAGResponse:
        """Validate the input query"""
        if not question or not question.strip():
            return RAGResponse(
                answer="Please provide a valid question.",
                sources=[],
                context_chunks=[],
                citations=[],
                metadata={},
                success=False,
                error_message="Empty question"
            )
        return RAGResponse(success=True, answer="", sources=[], context_chunks=[], citations=[], metadata={})
    
    def _create_no_results_response(self) -> RAGResponse:
        """Create response when no search results found"""
        return RAGResponse(
            answer="I don't have enough information in my knowledge base to answer this question. Please ensure documents have been processed and indexed.",
            sources=[],
            context_chunks=[],
            citations=[],
            metadata={"no_results": True},
            success=True
        )
    
    def _generate_llm_response(self, context_text: str, question: str, temperature: float) -> Dict:
        """Generate LLM response with proper prompting"""
        rag_prompt = self.prompt_template.create_rag_prompt(context_text, question)
        system_prompt = self.prompt_template.SYSTEM_PROMPT
        
        return self.llm_client.generate_response(
            rag_prompt, 
            temperature=temperature,
            system_prompt=system_prompt
        )
    
    def _create_llm_error_response(self, llm_response: Dict, context_chunks: List) -> RAGResponse:
        """Create response when LLM generation fails"""
        return RAGResponse(
            answer="I apologize, but I'm having trouble generating a response right now. Please try again.",
            sources=[],
            context_chunks=context_chunks,
            citations=[],
            metadata={"llm_error": llm_response["error"]},
            success=False,
            error_message=llm_response["error"]
        )
    
    def _build_final_response(
        self, llm_response: Dict, context_chunks: List, search_results: List,
        question: str, start_time, temperature: float, context_text: str, use_history: bool
    ) -> RAGResponse:
        """Build the final RAG response with all metadata"""
        # Use dict for O(1) lookups instead of set for deduplication
        sources_dict = {}
        for chunk in context_chunks:
            source_name = Path(chunk.source).stem
            sources_dict[source_name] = True
        sources = list(sources_dict.keys())
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Build detailed citations
        citations = []
        for i, result in enumerate(search_results[:len(context_chunks)]):
            chunk = result.chunk
            citation = Citation(
                source_file=Path(chunk.source).stem,
                chunk_id=chunk.chunk_id,
                excerpt=chunk.content[:100] + "..." if len(chunk.content) > 100 else chunk.content,
                page_info=chunk.metadata.get("page_info") if chunk.metadata else None,
                score=result.score
            )
            citations.append(citation)
        
        metadata = {
            "processing_time": processing_time,
            "chunks_retrieved": len(search_results),
            "chunks_used": len(context_chunks),
            "sources_count": len(sources),
            "temperature": temperature,
            "context_tokens": token_manager.count_tokens(context_text),
            "query_tokens": token_manager.count_tokens(question),
            "model": llm_response.get("model"),
            "eval_count": llm_response.get("eval_count", 0),
            "search_scores": [r.score for r in search_results[:3]],
            "reranking_enabled": self.reranker.is_enabled()
        }
        
        # Store in history if requested
        if use_history:
            query_context = QueryContext(
                query=question,
                retrieved_chunks=context_chunks,
                context_text=context_text,
                token_count=metadata["context_tokens"],
                temperature=temperature
            )
            self._add_to_history(query_context)
        
        logger.info(f"Query processed successfully in {processing_time:.2f}s")
        
        return RAGResponse(
            answer=llm_response["response"],
            sources=sources,
            context_chunks=context_chunks,
            citations=citations,
            metadata=metadata,
            success=True
        )
    
    def query_stream(
        self, 
        question: str, 
        temperature: Optional[float] = None,
        top_k: Optional[int] = None
    ):
        """Process a query and stream the response - yields (chunk, metadata) tuples"""
        # Early validation
        validation_response = self._validate_query(question)
        if not validation_response.success:
            yield validation_response.answer, {"error": True}
            return
        
        try:
            start_time = datetime.now()
            temperature = temperature or settings.llm.default_temperature
            top_k = top_k or settings.retrieval.top_k
            
            logger.info(f"Processing streaming query: {question[:100]}...")
            
            # Retrieve initial results (get more for reranking)
            initial_top_k = top_k * 3 if self.reranker.is_enabled() else top_k
            search_results = self.embedding_service.search(question, top_k=initial_top_k)
            if not search_results:
                yield "I don't have enough information in my knowledge base to answer this question.", {"error": True}
                return
            
            # Apply reranking if enabled
            if self.reranker.is_enabled():
                search_results = self._apply_reranking(question, search_results)
            
            # Process context
            context_chunks, context_text = self.context_optimizer.optimize_chunks(
                search_results, question
            )
            
            # Build citations
            citations = []
            for i, result in enumerate(search_results[:len(context_chunks)]):
                chunk = result.chunk
                citation = Citation(
                    source_file=Path(chunk.source).stem,
                    chunk_id=chunk.chunk_id,
                    excerpt=chunk.content[:100] + "..." if len(chunk.content) > 100 else chunk.content,
                    page_info=chunk.metadata.get("page_info") if chunk.metadata else None,
                    score=result.score
                )
                citations.append(citation)
            
            # Prepare prompt
            rag_prompt = self.prompt_template.create_rag_prompt(context_text, question)
            system_prompt = self.prompt_template.SYSTEM_PROMPT
            
            # Stream LLM response
            full_answer = ""
            for chunk in self.llm_client.generate_response_stream(
                rag_prompt, 
                temperature=temperature,
                system_prompt=system_prompt
            ):
                full_answer += chunk
                yield chunk, {"streaming": True}
            
            # Send final metadata
            processing_time = (datetime.now() - start_time).total_seconds()
            
            # Use dict for O(1) lookups
            sources_dict = {}
            for chunk in context_chunks:
                source_name = Path(chunk.source).stem
                sources_dict[source_name] = True
            sources = list(sources_dict.keys())
            
            final_metadata = {
                "streaming": False,
                "complete": True,
                "processing_time": processing_time,
                "sources": sources,
                "citations": [
                    {
                        "source": c.source_file,
                        "chunk_id": c.chunk_id,
                        "excerpt": c.excerpt,
                        "score": round(c.score, 3)
                    } for c in citations
                ],
                "chunks_used": len(context_chunks),
                "context_tokens": token_manager.count_tokens(context_text),
                "reranking_enabled": self.reranker.is_enabled()
            }
            
            yield "", final_metadata
            
            logger.info(f"Streaming query completed in {processing_time:.2f}s")
            
        except Exception as e:
            logger.error(f"Error in streaming query: {e}")
            yield f"\n\n[Error: {str(e)}]", {"error": True}
    
    def _apply_reranking(self, query: str, search_results: List[SearchResult]) -> List[SearchResult]:
        """Apply reranking to search results"""
        try:
            # Convert SearchResult to format expected by reranker
            results_for_reranking = [
                (result.chunk, result.score, result.rank) 
                for result in search_results
            ]
            
            # Rerank
            reranked = self.reranker.rerank(query, results_for_reranking)
            
            # Convert back to SearchResult format
            reranked_search_results = []
            for rerank_result in reranked:
                search_result = SearchResult(
                    chunk=rerank_result.chunk,
                    score=rerank_result.rerank_score,
                    rank=rerank_result.rank
                )
                reranked_search_results.append(search_result)
            
            logger.info(f"Reranking applied: {len(search_results)} -> {len(reranked_search_results)} results")
            return reranked_search_results
            
        except Exception as e:
            logger.error(f"Error applying reranking: {e}")
            # Fallback to original results
            return search_results[:self.reranker.top_n]
    
    def _add_to_history(self, context: QueryContext):
        """Add query context to history"""
        self.query_history.append(context)
        if len(self.query_history) > self.max_history:
            self.query_history = self.query_history[-self.max_history:]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get RAG engine statistics"""
        embedding_stats = self.embedding_service.get_stats()
        reranker_stats = self.reranker.get_stats()
        
        return {
            "embedding_service": embedding_stats,
            "llm_available": self.llm_client.is_available(),
            "llm_model": self.llm_client.model,
            "query_history_length": len(self.query_history),
            "cache_size": self.query_cache.size,
            "cache_max_size": self.query_cache.max_size,
            "reranker": reranker_stats,
            "is_ready": self.is_ready()
        }
    
    def is_ready(self) -> bool:
        """Check if RAG engine is ready to process queries"""
        return (
            self.embedding_service.is_ready() and 
            self.llm_client.is_available()
        )
    
    def rebuild_index(self, chunks: List[DocumentChunk]) -> bool:
        """Rebuild the vector index with new chunks"""
        try:
            logger.info("Rebuilding vector index...")
            success = self.embedding_service.build_index(chunks)
            
            if success:
                logger.info("Vector index rebuilt successfully")
            else:
                logger.error("Failed to rebuild vector index")
            
            return success
            
        except Exception as e:
            logger.error(f"Error rebuilding index: {e}")
            return False