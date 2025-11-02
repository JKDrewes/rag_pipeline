# Evaluation Test Set

This directory contains test sets for RAG evaluation.

## test_set.json Format

```json
[
  {
    "question": "Your question here",
    "ground_truth": "Expected answer here"
  }
]
```

## Creating a Good Test Set

1. **Cover diverse topics** - Include questions across all your document domains
2. **Mix question types** - Factual, inferential, comparative, etc.
3. **Include edge cases** - Questions that might be difficult or ambiguous
4. **Ground truth quality** - Write clear, accurate expected answers
5. **Size** - Start with 10-20 questions, expand to 50+ for production

## Example Questions

**Factual:**
- "What is X?"
- "When did Y happen?"
- "Who is responsible for Z?"

**Inferential:**
- "Why does X occur?"
- "How does Y relate to Z?"
- "What are the implications of X?"

**Comparative:**
- "What is the difference between X and Y?"
- "How does X compare to Y?"

## Metrics Tracked

- **Faithfulness**: Answer grounded in retrieved context
- **Answer Relevancy**: Answer addresses the question
- **Context Precision**: Relevant chunks ranked high
- **Context Recall**: All relevant info retrieved
