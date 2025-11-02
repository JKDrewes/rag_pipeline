# Local RAG Pipeline

A production-ready RAG system running entirely on your local machine. Chat with your documents using AI with complete privacy.

**Quick Start:** `python setup.py` → `python main.py` → http://localhost:7860

## Features

- **100% Local** - Complete privacy, no external API calls
- **Hybrid Search** - BM25 + FAISS semantic search with reranking (15-30% better accuracy)
- **Multi-format Support** - PDFs with OCR, text files, markdown
- **Streaming Responses** - Real-time LLM output with detailed citations
- **Query Caching** - 99% faster repeated queries
- **Incremental Indexing** - Add documents in seconds (350x faster)
- **Web UI + CLI** - Gradio interface and command-line tools

## Installation

**Prerequisites:** Python 3.8+, [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki), [Ollama](https://ollama.ai)

```bash
git clone https://github.com/JKDrewes/local-rag-pipeline.git
cd local-rag-pipeline
python setup.py                # Automated setup (installs dependencies, creates .env)
ollama pull gemma3:4b          # Main LLM (5GB RAM required)
ollama pull tinyllama          # Evaluation model (637MB, memory-efficient)
python main.py --process       # Process your documents (first time only)
python main.py                 # Start web interface at http://localhost:7860
```

## Usage

**Web UI:** 
1. Place your documents in `data/input/` directory
2. Start the application: `python main.py` 
3. Click "Process Documents" button (or run `python main.py --process` beforehand)
4. Ask questions in the chat interface

**CLI:**
```bash
python main.py --process              # Process documents
python main.py --query "question"     # Ask question
python main.py --stats                # Show statistics
python main.py --evaluate             # Run RAGAS evaluation
python main.py --eval-dashboard       # Launch evaluation dashboard
python setup.py --validate            # Verify setup
```

**Configuration:** Edit `.env` for basic settings (model, paths, port). Edit `config/config.yaml` for advanced options (chunking, retrieval parameters, feature toggles).

## Architecture

**Processing:** Extract text (PyMuPDF/Tesseract) → Chunk → Clean → Embed (sentence-transformers)
**Indexing:** FAISS vector index + BM25 keyword index
**Query:** Hybrid search (BM25 + semantic) → Cross-encoder reranking → Context optimization → LLM generation → Caching

## Troubleshooting

Run `python setup.py --validate` to check your setup.

**Tesseract not found:** Install from [here](https://github.com/UB-Mannheim/tesseract/wiki), update `TESSERACT_PATH` in `.env`
**Ollama issues:** Run `ollama serve`, then `ollama pull gemma3:4b` and `ollama pull tinyllama`
**Out of memory:** Evaluation uses `tinyllama` (637MB) by default. Configure in `config.yaml` under `models.llm.eval_model`
**Port in use:** Run `python stop.py`
**Debug:** Run with `--debug` flag, check `logs/rag_pipeline.log`

## Key Features

**Hybrid Search:** Combines BM25 keyword + FAISS semantic search using Reciprocal Rank Fusion. Configure weights in `config/config.yaml`.

**Reranking:** Two-stage retrieval (fast FAISS → precise cross-encoder) for 15-30% better accuracy. Models: `ms-marco-MiniLM-L-6-v2` (fast, default), `L-12-v2` (better), `electra-base` (best).

**Incremental Indexing:** Add documents in ~1s vs 350s full rebuild. Use for new documents; rebuild only when updating existing files or fixing bugs.

**Performance:** Streaming responses (~0.5s first token), query caching (99% faster hits), detailed citations with relevance scores.

**RAGAS Evaluation:** Automated quality metrics (faithfulness, answer relevancy, context precision/recall), metrics tracking, A/B testing, and evaluation dashboard.

Configure all features in `config/config.yaml`.

## Evaluation

⚠️ **UNDER CONSTRUCTION** - RAGAS evaluation currently disabled in UI due to memory constraints.

**The Challenge:** Proper evaluation requires:
- Generating answers with **main model** (gemma3:4b - 5GB RAM)
- Assessing quality with **evaluation model** (additional 5GB+ RAM)
- **Total: 10GB+ RAM needed** for meaningful evaluation

**Why Disabled:** Evaluating a smaller backup model provides no useful insights about the actual user-facing model's quality.

**Workarounds:**
- **Manual Testing:** Use Chat interface to assess quality yourself
- **CLI Evaluation:** Run `python main.py --evaluate` when you have 16GB+ RAM available
- **Future:** Will implement batch processing and model unloading strategies

**For High-Memory Systems (16GB+ RAM):**
Edit `config/config.yaml` to enable full evaluation:
```yaml
evaluation:
  enabled: true  # Use main model for both generation and evaluation
  llm:
    model: gemma3:4b  # Same as chat model
```

See `docs/EVALUATION.md` for technical details and CLI usage.

## Stack

Ollama (LLM) • FAISS (vector search) • Sentence Transformers (embeddings) • rank-bm25 (keyword search) • RAGAS (evaluation) • Gradio (UI) • Tesseract (OCR) • PyTorch

---

*Last Updated: November 1, 2025*