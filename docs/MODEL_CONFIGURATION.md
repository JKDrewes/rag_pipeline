# Model Configuration Guide

## Overview

The RAG Pipeline uses two different Ollama models to optimize for both quality and memory efficiency:

- **Main Model** (`gemma3:4b`): Used for chat and answer generation - 5GB RAM required
- **Evaluation Model** (`tinyllama`): Used for RAGAS evaluation - 637MB RAM required

## Why Two Models?

**Memory Efficiency:** RAGAS evaluation loads the model multiple times (once per metric per test case), which can exhaust system memory with larger models. Using `tinyllama` for evaluation allows systems with 4-8GB RAM to run evaluations successfully.

**Quality vs Resources:** Chat responses use the full-quality `gemma3:4b` model where accuracy matters most. Evaluation uses the smaller `tinyllama` model since it's only assessing quality, not generating end-user content.

## Configuration

### config/config.yaml (Recommended)

```yaml
models:
  llm:
    name: gemma3:4b          # Main chat model
    eval_model: tinyllama    # Evaluation model
```

### Evaluation-specific override

```yaml
evaluation:
  llm:
    model: tinyllama         # Override for RAGAS evaluation
```

The evaluation uses models in this priority:
1. `evaluation.llm.model` (if specified)
2. `models.llm.eval_model` (default: tinyllama)
3. Environment variable `OLLAMA_EVAL_MODEL`

## Installing Models

```bash
# Install both models
ollama pull gemma3:4b     # 5GB - Main chat model
ollama pull tinyllama     # 637MB - Evaluation model

# Verify installation
ollama list
```

## Alternative Models

### Main Chat Models
- `gemma3:4b` (3.3GB) - **Default**, good balance
- `mistral` (4.4GB) - Higher quality, more memory
- `llama2` (3.8GB) - Good alternative
- `phi3:mini` (2.3GB) - Smaller, lower quality

### Evaluation Models
- `tinyllama` (637MB) - **Default**, very efficient
- `phi3:mini` (2.3GB) - Better quality, more memory
- `gemma2:2b` (1.6GB) - Middle ground

## Memory Requirements

| Configuration | RAM Required | Use Case |
|--------------|--------------|----------|
| Chat only | ~5GB | Normal usage without evaluation |
| Chat + Evaluation (tinyllama) | ~5GB | Recommended for most systems |
| Chat + Evaluation (same model) | ~10GB | High-memory systems only |

## Changing Models

1. **Edit config/config.yaml**:
   ```yaml
   models:
     llm:
       name: mistral           # Your preferred chat model
       eval_model: phi3:mini   # Your preferred eval model
   ```

2. **Pull new models**:
   ```bash
   ollama pull mistral
   ollama pull phi3:mini
   ```

3. **Restart application**:
   ```bash
   python stop.py
   python main.py
   ```

## Troubleshooting

**Out of Memory during evaluation:**
- Use smaller eval model: `tinyllama` or `phi3:mini`
- Close other applications to free RAM
- Reduce batch size in `config.yaml`: `evaluation.batch_size: 1`

**Model not found:**
- Run `ollama list` to see installed models
- Pull missing model: `ollama pull <model-name>`
- Check model name matches config exactly

**Slow evaluation:**
- Smaller models are faster: `tinyllama` completes in ~5 minutes
- Larger models take 15-30 minutes for 3 test cases
- Progress shown in logs and progress bar

---

*Last Updated: November 1, 2025*
