"""
Web interface module for RAG Pipeline using Gradio
"""

import warnings
warnings.filterwarnings("ignore", message=".*tuples.*deprecated.*", category=UserWarning)

import gradio as gr
import sys
import os
import subprocess
import psutil
import pandas as pd
from typing import Tuple, List, Dict, Any, Optional
from pathlib import Path

from ..core.settings import settings
from ..core.utils import logger_instance, SystemUtils
from ..core.rag_engine import RAGEngine
from ..core.document_processor import DocumentProcessor
from ..core.embedding_service import EmbeddingService
from .evaluation_dashboard import EvaluationDashboard

logger = logger_instance.get_logger("WebInterface")


class RAGInterface:
    """Main web interface class"""
    
    def __init__(self):
        self.rag_engine: Optional[RAGEngine] = None
        self.document_processor: Optional[DocumentProcessor] = None
        self.embedding_service: Optional[EmbeddingService] = None
        self.conversation_history = []
        
        # Lazy-load evaluation dashboard to save memory
        self._eval_dashboard = None
        
        # Initialize components
        self._initialize_components()
    
    @property
    def eval_dashboard(self):
        """Lazy-load evaluation dashboard only when needed"""
        if self._eval_dashboard is None:
            logger.info("Lazy-loading evaluation dashboard...")
            self._eval_dashboard = EvaluationDashboard()
            # Share RAG engine with evaluation dashboard
            self._eval_dashboard._rag_engine = self.rag_engine
            self._eval_dashboard._embedding_service = self.embedding_service
        return self._eval_dashboard
    
    def _initialize_components(self):
        """Initialize RAG components"""
        try:
            import psutil
            
            # Log memory before initialization
            memory_before = psutil.virtual_memory()
            logger.info(f"Memory before initialization: {memory_before.available / (1024**3):.2f} GB available")
            logger.info("Initializing RAG components...")
            
            # Initialize services
            self.embedding_service = EmbeddingService()
            logger.info(f"Embedding service loaded. Memory: {psutil.virtual_memory().available / (1024**3):.2f} GB available")
            
            self.document_processor = DocumentProcessor()
            
            self.rag_engine = RAGEngine(self.embedding_service)
            logger.info(f"RAG engine loaded. Memory: {psutil.virtual_memory().available / (1024**3):.2f} GB available")
            
            # Try to load existing index
            if not self.rag_engine.initialize():
                logger.warning("RAG engine initialization incomplete - will need to process documents")
            
            # Log final memory
            memory_after = psutil.virtual_memory()
            memory_used = (memory_before.available - memory_after.available) / (1024**3)
            logger.info(f"Initialization complete. Used {memory_used:.2f} GB, {memory_after.available / (1024**3):.2f} GB available")
            
        except Exception as e:
            logger.error(f"Error initializing components: {e}")
    
    def process_documents(self, use_incremental: bool, progress=gr.Progress()) -> str:
        """Process documents and build/update index"""
        try:
            # Early validation
            if not self.document_processor:
                return "Error: Document processor not initialized"
            
            if not self.embedding_service:
                return "Error: Embedding service not initialized"
            
            # Check if index already exists and RAG is ready
            if self.rag_engine and self.rag_engine.is_ready():
                # RAG already initialized, continue with processing
                pass
            elif self.embedding_service.vector_store:
                # Index exists but RAG not initialized - try to initialize
                progress(0.05, desc="Loading existing index...")
                if self.rag_engine:
                    self.rag_engine.initialize()
            
            # Step 1: Process documents
            progress(0.1, desc="Processing documents...")
            results = self.document_processor.process_directory()
            
            if not results:
                return "Error: No documents found to process"
            
            # Step 2: Check for incremental indexing
            if use_incremental and self.embedding_service.vector_store:
                return self._process_incremental_indexing(progress)
            
            else:
                # Full rebuild
                progress(0.5, desc="Loading all documents...")
                chunks = self.document_processor.load_processed_documents()
                
                if not chunks:
                    return "Error: No text chunks extracted from documents"
                
                # Build full index
                progress(0.7, desc="Building vector index...")
                success = self.embedding_service.build_index(chunks)
                
                if not success:
                    return "Error: Failed to build vector index"
                
                # Verify embedding service is ready after build
                progress(0.9, desc="Verifying index...")
                if not self.embedding_service.is_ready():
                    logger.error("Embedding service not ready after build_index!")
                    logger.error(f"Vector store: {self.embedding_service.vector_store}")
                    logger.error(f"Vector store size: {self.embedding_service.vector_store.size if self.embedding_service.vector_store else 'None'}")
                    return "Error: Index built but embedding service not ready"
                
                if self.embedding_service.vector_store:
                    logger.info(f"✓ Embedding service ready with {self.embedding_service.vector_store.size} vectors")
                logger.info(f"✓ RAG engine ready: {self.rag_engine.is_ready() if self.rag_engine else 'No engine'}")
                
                progress(1.0, desc="Complete!")
                
                # Generate full summary
                return self._generate_processing_summary(results, chunks)
            
        except Exception as e:
            logger.error(f"Error processing documents: {e}")
            return f"Error: {str(e)}"
    
    def _generate_processing_summary(self, results: Dict, chunks: List) -> str:
        """Generate processing summary"""
        successful = sum(1 for r in results.values() if r.success)
        total_files = len(results)
        
        summary = f"""✅ Full Index Built!
            
Files Processed: {successful}/{total_files}
Text Chunks Created: {len(chunks)}
Vector Index Status: Ready
            
Processed Files:"""
        
        for file_path, result in results.items():
            filename = Path(file_path).name
            status = "✅" if result.success else "❌"
            chunks_info = f" ({result.chunks_created} chunks)" if result.success else ""
            summary += f"\n{status} {filename}{chunks_info}"
        
        return summary
    
    def _process_incremental_indexing(self, progress):
        """Handle incremental document indexing"""
        progress(0.4, desc="Checking for new documents...")
        
        indexed_docs = self.embedding_service.get_indexed_documents()
        unindexed_files = self.document_processor.get_unindexed_files(indexed_docs)
        
        if not unindexed_files:
            if self.rag_engine and not self.rag_engine.is_ready():
                progress(0.5, desc="Initializing RAG engine...")
                self.rag_engine.initialize()
            return "✅ All documents already indexed. No new documents to add."
        
        progress(0.6, desc=f"Loading {len(unindexed_files)} new documents...")
        new_chunks = self.document_processor.load_chunks_from_files(unindexed_files)
        
        if not new_chunks:
            return "Error: No chunks extracted from new documents"
        
        progress(0.8, desc="Adding to existing index...")
        success = self.embedding_service.add_documents_incremental(new_chunks)
        
        if not success:
            return "Error: Failed to add documents to index"
        
        progress(0.9, desc="Initializing RAG engine...")
        if self.rag_engine:
            self.rag_engine.initialize()
        
        progress(1.0, desc="Complete!")
        return self._generate_incremental_summary(unindexed_files, new_chunks, indexed_docs)
    
    def _generate_incremental_summary(self, new_files: List, chunks: List, indexed_docs: List) -> str:
        """Generate incremental indexing summary"""
        summary = f"""✅ Incremental Update Complete!
            
New Documents Added: {len(new_files)}
New Chunks Added: {len(chunks)}
Total Documents in Index: {len(indexed_docs) + len(new_files)}
Vector Index Status: Ready
            
New Files Added:"""
        
        for file_path in new_files:
            summary += f"\n✅ {file_path.name}"
        
        summary += f"\n\n💡 Tip: Incremental indexing is much faster than rebuilding!"
        
        return summary
    
    def answer_question(
        self, 
        question: str, 
        temperature: float,
        top_k: int,
        show_sources: bool,
        use_streaming: bool,
        history: List[Dict]
    ):
        """Answer a question using RAG - supports streaming"""
        # Early validation
        if not question.strip():
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": "Please enter a question."})
            yield history, ""
            return
        
        if not self.rag_engine or not self.rag_engine.is_ready():
            # Provide more specific error message
            if self.rag_engine and self.embedding_service:
                if not self.embedding_service.is_ready():
                    error_msg = "⚠️ RAG system is not ready. Please click 'Process Documents' first."
                elif not self.rag_engine.llm_client.is_available():
                    error_msg = "⚠️ Ollama LLM service is not available. Please start Ollama with: `ollama serve`"
                else:
                    error_msg = "⚠️ RAG system is not ready. Please process documents first."
            else:
                error_msg = "⚠️ RAG system is not initialized."
            
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": error_msg})
            yield history, ""
            return
        
        try:
            if use_streaming:
                yield from self._handle_streaming_response(history, question, temperature, top_k, show_sources)
            else:
                yield from self._handle_cached_response(history, question, temperature, top_k, show_sources)
            
        except Exception as e:
            logger.error(f"Error answering question: {e}")
            error_msg = f"Unexpected error: {str(e)}"
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": error_msg})
            yield history, ""
    
    def _handle_streaming_response(self, history, question, temperature, top_k, show_sources):
        """Handle streaming response with incremental updates"""
        full_answer = ""
        
        for chunk, metadata in self.rag_engine.query_stream(
            question=question,
            temperature=temperature,
            top_k=top_k
        ):
            if metadata.get("error"):
                history.append({"role": "user", "content": question})
                history.append({"role": "assistant", "content": chunk})
                yield history, ""
                return
            
            if metadata.get("streaming"):
                full_answer += chunk
                if history and history[-1].get("role") == "assistant" and len(history) >= 2 and history[-2].get("content") == question:
                    history[-1]["content"] = full_answer
                else:
                    history.append({"role": "user", "content": question})
                    history.append({"role": "assistant", "content": full_answer})
                yield history, ""
            
            elif metadata.get("complete") and show_sources:
                sources_info = self._format_citations(metadata)
                history[-1]["content"] = full_answer + sources_info
                yield history, ""
    
    def _handle_cached_response(self, history, question, temperature, top_k, show_sources):
        """Handle non-streaming cached response"""
        response = self.rag_engine.query(
            question=question,
            temperature=temperature,
            top_k=top_k,
            use_cache=True
        )
        
        if not response.success:
            error_msg = f"Error: {response.error_message}"
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": error_msg})
            yield history, ""
            return
        
        answer = self._format_answer(response, show_sources)
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})
        yield history, ""
    
    def _format_answer(self, response, show_sources: bool) -> str:
        """Format the RAG response with optional sources and metadata"""
        answer = response.answer
        
        # Add detailed citations if requested
        if show_sources and response.citations:
            citations_text = "\n\n**Sources & Citations:**\n"
            for i, citation in enumerate(response.citations, 1):
                citations_text += f"\n{i}. **{citation.source_file}** (Chunk {citation.chunk_id})\n"
                citations_text += f"   - Relevance: {(1 - citation.score):.1%}\n"
                citations_text += f"   - Excerpt: *\"{citation.excerpt}\"*\n"
            answer += citations_text
        
        # Add metadata info
        if response.metadata:
            processing_time = response.metadata.get('processing_time', 0)
            chunks_used = response.metadata.get('chunks_used', 0)
            context_tokens = response.metadata.get('context_tokens', 0)
            reranking = "🔄 Reranked" if response.metadata.get('reranking_enabled') else ""
            
            metadata_info = f"\n---\n⏱️ {processing_time:.2f}s | 📄 {chunks_used} chunks | 🔤 {context_tokens} tokens"
            if reranking:
                metadata_info += f" | {reranking}"
            answer += metadata_info
        
        return answer
    
    def _format_citations(self, metadata: Dict) -> str:
        """Format citations from streaming metadata"""
        citations_text = ""
        
        if metadata.get("citations"):
            citations_text = "\n\n**Sources & Citations:**\n"
            for i, citation in enumerate(metadata["citations"], 1):
                citations_text += f"\n{i}. **{citation['source']}** (Chunk {citation['chunk_id']})\n"
                citations_text += f"   - Relevance: {(1 - citation['score']):.1%}\n"
                citations_text += f"   - Excerpt: *\"{citation['excerpt']}\"*\n"
        
        if metadata.get("processing_time"):
            processing_time = metadata["processing_time"]
            chunks_used = metadata.get("chunks_used", 0)
            context_tokens = metadata.get("context_tokens", 0)
            reranking = "🔄 Reranked" if metadata.get("reranking_enabled") else ""
            
            citations_text += f"\n---\n⏱️ {processing_time:.2f}s | 📄 {chunks_used} chunks | 🔤 {context_tokens} tokens"
            if reranking:
                citations_text += f" | {reranking}"
        
        return citations_text
    
    def get_system_status(self) -> str:
        """Get system status information"""
        try:
            if not self.rag_engine:
                return "RAG system not initialized"
            
            stats = self.rag_engine.get_stats()
            embedding_stats = stats.get('embedding_service', {})
            
            reranker_stats = stats.get('reranker', {})
            reranker_status = '✅ Enabled' if reranker_stats.get('enabled') else '❌ Disabled'
            reranker_model = reranker_stats.get('model', 'N/A')
            
            # Get indexed documents count
            indexed_docs_count = 0
            if self.embedding_service and self.embedding_service.vector_store:
                indexed_docs = self.embedding_service.get_indexed_documents()
                indexed_docs_count = len(indexed_docs)
            
            status_text = f"""System Status
            
RAG Engine: {'Ready' if stats['is_ready'] else 'Not Ready'}
LLM Model: {stats['llm_model']} ({'Available' if stats['llm_available'] else 'Unavailable'})
Embedding Model: {embedding_stats.get('embedding_model', 'Unknown')}
Vector Index: {embedding_stats.get('total_vectors', 0)} vectors
Index Status: {embedding_stats.get('status', 'Unknown')}
Indexed Documents: {indexed_docs_count}
Query Cache: {stats.get('cache_size', 0)}/{stats.get('cache_max_size', 100)} entries
Reranker: {reranker_status} ({reranker_model})
            
Configuration:
- Max Tokens: {settings.llm.max_tokens}
- Chunk Size: {settings.documents.chunk_size}
- Top-K Retrieval: {settings.retrieval.top_k}
- Vector Index Type: {settings.vector_store['index_type']}
- Reranking Top-N: {reranker_stats.get('top_n', 5)}
            
Directories:
- Input: {settings.documents.input_dir}
- Output: {settings.documents.output_dir}
- Vector Store: {settings.vector_store['save_path']}"""
            
            return status_text
            
        except Exception as e:
            logger.error(f"Error getting system status: {e}")
            return f"Error getting status: {str(e)}"
    
    def clear_conversation(self) -> List[Dict]:
        """Clear conversation history"""
        return []
    
    def create_interface(self) -> gr.Blocks:
        """Create Gradio interface"""
        interface = gr.Blocks(
            title=settings.ui.title,
            css=""".gradio-container {max-width: 1200px !important}"""
        )
        
        with interface:
            self._create_header()
            
            with gr.Tabs() as tabs:
                chat_components = self._create_chat_tab()
                doc_components = self._create_documents_tab()
                # eval_components = self._create_evaluation_tab()  # DISABLED: Memory constraints
                status_components = self._create_status_tab()
            
            self._setup_event_handlers(chat_components, doc_components, status_components)
        
        return interface
    
    def _create_header(self):
        """Create interface header"""
        gr.Markdown(f"""# {settings.ui.title}
{settings.ui.description}

*Powered by Ollama, Sentence Transformers, and FAISS*""")
    
    def _create_chat_tab(self) -> Dict[str, Any]:
        """Create chat tab components"""
        with gr.Tab("Chat", id="chat"):
            with gr.Row():
                chat_components = self._create_chat_column()
                settings_components = self._create_settings_column()
        
        return {**chat_components, **settings_components}
    
    def _create_chat_column(self) -> Dict[str, Any]:
        """Create main chat column"""
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                label="Conversation",
                height=500,
                show_copy_button=True,
                bubble_full_width=False,
                type="messages"
            )
            
            with gr.Row():
                question_input = gr.Textbox(
                    placeholder="Ask a question about your documents...",
                    label="Your Question",
                    lines=2,
                    scale=4
                )
                submit_btn = gr.Button("Ask", variant="primary", scale=1)
            
            with gr.Row():
                clear_btn = gr.Button("Clear Conversation", variant="secondary")
        
        return {
            "chatbot": chatbot,
            "question_input": question_input,
            "submit_btn": submit_btn,
            "clear_btn": clear_btn
        }
    
    def _create_settings_column(self) -> Dict[str, Any]:
        """Create settings column"""
        with gr.Column(scale=1):
            gr.Markdown("### Settings")
            
            temperature = gr.Slider(
                minimum=0.0,
                maximum=1.0,
                step=0.1,
                value=settings.llm.default_temperature,
                label="Temperature",
                info="Controls response creativity"
            )
            
            top_k = gr.Slider(
                minimum=1,
                maximum=10,
                step=1,
                value=settings.retrieval.top_k,
                label="Top-K Results",
                info="Number of documents to retrieve"
            )
            
            show_sources = gr.Checkbox(
                value=True,
                label="Show Citations",
                info="Include detailed citations"
            )
            
            use_streaming = gr.Checkbox(
                value=True,
                label="Stream Responses",
                info="Real-time response streaming"
            )
        
        return {
            "temperature": temperature,
            "top_k": top_k,
            "show_sources": show_sources,
            "use_streaming": use_streaming
        }
    
    def _create_documents_tab(self) -> Dict[str, Any]:
        """Create documents tab"""
        with gr.Tab("Documents", id="docs"):
            gr.Markdown("""### Document Processing
                    
Process PDF and text files to build your knowledge base.""")
            
            with gr.Row():
                with gr.Column():
                    use_incremental = gr.Checkbox(
                        value=True,
                        label="Incremental Indexing",
                        info="Add only new documents (faster)"
                    )
                    
                    process_btn = gr.Button(
                        "Process Documents", 
                        variant="primary",
                        size="lg"
                    )
                    
                    processing_output = gr.Markdown(
                        label="Processing Status",
                        value="Click 'Process Documents' to start.\n\n💡 Incremental mode only adds new documents."
                    )
        
        return {
            "process_btn": process_btn,
            "processing_output": processing_output,
            "use_incremental": use_incremental
        }
    
    def _create_status_tab(self) -> Dict[str, Any]:
        """Create status tab"""
        with gr.Tab("Status", id="status"):
            with gr.Row():
                with gr.Column():
                    status_btn = gr.Button(
                        "Refresh Status", 
                        variant="secondary"
                    )
                    
                    status_output = gr.Markdown(
                        value=self.get_system_status()
                    )
        
        return {
            "status_btn": status_btn,
            "status_output": status_output
        }
    
    def _create_evaluation_tab(self) -> Dict[str, Any]:
        """Create evaluation tab with RAGAS metrics"""
        with gr.Tab("Evaluation", id="evaluation"):
            gr.Markdown("""### RAG Evaluation Dashboard
            
⚠️ **UNDER CONSTRUCTION** ⚠️

This feature is currently disabled due to memory constraints. RAGAS evaluation requires:
- Evaluating answers generated by the **main model** (gemma3:4b - 5GB RAM)
- Using an **evaluation model** to assess quality (requires additional 5GB+ RAM)
- Total: ~10GB+ RAM needed for proper evaluation

**Why disabled:**
- Evaluating a smaller model (tinyllama) with itself provides no meaningful insights
- Most systems don't have enough RAM to load both models simultaneously
- Current implementation would only evaluate the backup model, not the actual user-facing model

**Workarounds:**
- Use systems with 16GB+ RAM for evaluation
- Use CLI with `--evaluate` when you have more memory available
- Manually test quality through the Chat interface

See `EVALUATION.md` for technical details.""")
            
            with gr.Tabs():
                # Metrics History Tab
                with gr.Tab("📊 Metrics History"):
                    with gr.Column():
                        history_refresh_btn = gr.Button("Refresh History", variant="secondary")
                        history_output = gr.Dataframe(
                            label="Evaluation History",
                            value=pd.DataFrame(),
                            interactive=False,
                            wrap=True
                        )
                
                # Run Evaluation Tab
                with gr.Tab("▶️ Run Evaluation"):
                    with gr.Column():
                        gr.Markdown("Run RAGAS evaluation on your test set")
                        
                        with gr.Row():
                            eval_config_name = gr.Textbox(
                                label="Configuration Name",
                                value="default",
                                placeholder="e.g., baseline, hybrid_enabled"
                            )
                        
                        eval_run_btn = gr.Button("Run Evaluation", variant="primary", size="lg")
                        eval_output = gr.Markdown(label="Evaluation Results")
                
                # A/B Testing Tab
                with gr.Tab("🔬 A/B Testing"):
                    with gr.Column():
                        gr.Markdown("Compare two different RAG configurations")
                        
                        with gr.Row():
                            with gr.Column():
                                ab_exp_name = gr.Textbox(
                                    label="Experiment Name",
                                    placeholder="e.g., hybrid_vs_vector"
                                )
                                ab_config_a = gr.Code(
                                    label="Config A (JSON)",
                                    language="json",
                                    value='{\n  "hybrid_search.enabled": false\n}'
                                )
                            
                            with gr.Column():
                                ab_config_b = gr.Code(
                                    label="Config B (JSON)",
                                    language="json",
                                    value='{\n  "hybrid_search.enabled": true\n}'
                                )
                        
                        ab_run_btn = gr.Button("Run A/B Test", variant="primary", size="lg")
                        ab_output = gr.Markdown(label="A/B Test Results")
                        
                        ab_history_btn = gr.Button("View Past Experiments", variant="secondary")
                        ab_history_output = gr.Dataframe(
                            label="Experiment History",
                            value=pd.DataFrame(),
                            interactive=False,
                            wrap=True
                        )
                
                # Documentation Tab
                with gr.Tab("📖 Help"):
                    gr.Markdown("""### About RAGAS Metrics
                    
**Faithfulness**: Measures whether the answer is factually consistent with the retrieved context. Higher is better.

**Answer Relevancy**: Measures how relevant the answer is to the question. Higher is better.

**Context Precision**: Measures whether the most relevant chunks are ranked higher. Higher is better.

**Context Recall**: Measures whether all relevant information needed to answer was retrieved. Higher is better.

### Creating Test Sets

Edit `data/evaluation/test_set.json` with this format:

```json
[
  {
    "question": "What is a Genestealer Cult?",
    "ground_truth": "A Genestealer Cult is a xenos organization..."
  }
]
```

### Configuration Overrides

For A/B testing, use dot notation for nested config:

```json
{
  "hybrid_search.enabled": true,
  "retrieval.top_k": 10,
  "llm.default_temperature": 0.5
}
```
                    """)
        
        return {
            "history_refresh_btn": history_refresh_btn,
            "history_output": history_output,
            "eval_config_name": eval_config_name,
            "eval_run_btn": eval_run_btn,
            "eval_output": eval_output,
            "ab_exp_name": ab_exp_name,
            "ab_config_a": ab_config_a,
            "ab_config_b": ab_config_b,
            "ab_run_btn": ab_run_btn,
            "ab_output": ab_output,
            "ab_history_btn": ab_history_btn,
            "ab_history_output": ab_history_output
        }
    
    def _setup_event_handlers(self, chat_components: Dict, doc_components: Dict, status_components: Dict, eval_components: Optional[Dict] = None):
        """Setup all event handlers"""
        # Extract components for cleaner code
        chatbot = chat_components["chatbot"]
        question_input = chat_components["question_input"]
        submit_btn = chat_components["submit_btn"]
        clear_btn = chat_components["clear_btn"]
        temperature = chat_components["temperature"]
        top_k = chat_components["top_k"]
        show_sources = chat_components["show_sources"]
        use_streaming = chat_components["use_streaming"]
        
        process_btn = doc_components["process_btn"]
        processing_output = doc_components["processing_output"]
        use_incremental_checkbox = doc_components["use_incremental"]
        
        status_btn = status_components["status_btn"]
        status_output = status_components["status_output"]
        
        # Extract evaluation components (if enabled)
        if eval_components:
            history_refresh_btn = eval_components["history_refresh_btn"]
            history_output = eval_components["history_output"]
            eval_config_name = eval_components["eval_config_name"]
            eval_run_btn = eval_components["eval_run_btn"]
            eval_output = eval_components["eval_output"]
            ab_exp_name = eval_components["ab_exp_name"]
            ab_config_a = eval_components["ab_config_a"]
            ab_config_b = eval_components["ab_config_b"]
            ab_run_btn = eval_components["ab_run_btn"]
            ab_output = eval_components["ab_output"]
            ab_history_btn = eval_components["ab_history_btn"]
            ab_history_output = eval_components["ab_history_output"]
        
        # Setup event handlers
        submit_btn.click(
            fn=self.answer_question,
            inputs=[question_input, temperature, top_k, show_sources, use_streaming, chatbot],
            outputs=[chatbot, question_input]
        )
        
        question_input.submit(
            fn=self.answer_question,
            inputs=[question_input, temperature, top_k, show_sources, use_streaming, chatbot],
            outputs=[chatbot, question_input]
        )
        
        clear_btn.click(
            fn=self.clear_conversation,
            outputs=[chatbot]
        )
        
        process_btn.click(
            fn=self.process_documents,
            inputs=[use_incremental_checkbox],
            outputs=[processing_output]
        )
        
        status_btn.click(
            fn=self.get_system_status,
            outputs=[status_output]
        )
        
        # Evaluation event handlers (only if eval components exist)
        if eval_components:
            history_refresh_btn.click(
                fn=self.eval_dashboard.get_metrics_history,
                outputs=[history_output]
            )
            
            eval_run_btn.click(
                fn=self.eval_dashboard.run_evaluation_ui,
                inputs=[eval_config_name],
                outputs=[eval_output, history_output]
            )
            
            ab_run_btn.click(
                fn=self.eval_dashboard.run_ab_test_ui,
                inputs=[ab_exp_name, ab_config_a, ab_config_b],
                outputs=[ab_output, ab_history_output]
            )
            
            ab_history_btn.click(
                fn=self.eval_dashboard.get_experiments_history,
                outputs=[ab_history_output]
            )
    
    def launch(self, share: Optional[bool] = None, debug: Optional[bool] = None):
        """Launch the web interface"""
        final_share = share if share is not None else settings.ui.share
        final_debug = debug if debug is not None else settings.app.get('debug', False)
        
        try:
            interface = self.create_interface()
            
            logger.info(f"Launching web interface on {settings.ui.host}:{settings.ui.port}")
            
            interface.launch(
                server_name=settings.ui.host,
                server_port=settings.ui.port,
                share=final_share,
                debug=final_debug,
                show_error=True,
                quiet=False
            )
            
        except Exception as e:
            logger.error(f"Error launching interface: {e}")
            raise
        finally:
            if hasattr(interface, 'close'):
                interface.close()