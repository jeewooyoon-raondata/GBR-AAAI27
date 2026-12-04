"""E5 embedding wrapper for intfloat/multilingual-e5-large-instruct.

e5-instruct is asymmetric:
  - queries  : "Instruct: {task}\nQuery: {text}"
  - passages : raw text (no prefix)
Embeddings are mean-pooled and L2-normalised, so cosine == dot product.
SentenceTransformer handles pooling/normalisation; we only manage the prefixing.
"""
from __future__ import annotations

import numpy as np

DEFAULT_MODEL = "intfloat/multilingual-e5-large-instruct"
# PropRAG's 'query_to_passage' linking instruction (prompts/linking.py), used for
# both proposition and passage retrieval. Documents/props/entities use no instruction.
DEFAULT_TASK = ("Given a question, retrieve relevant sentences that best answer the question. "
                "Please make sure each sentence is connected to the next through at least a shared entity.")


def _instruct(task: str, text: str) -> str:
    return f"Instruct: {task}\nQuery: {text}"


class E5Embedder:
    """Asymmetric text encoder. Queries get a model-specific prefix, passages are raw;
    both L2-normalised (cosine == dot). Supports two query-prefix conventions:
      - e5-instruct (default): "Instruct: {task}\nQuery: {text}"
      - explicit `query_prompt` (e.g. BGE: "Represent this sentence for searching
        relevant passages: ") -> prepended verbatim to each query.
    """
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cuda",
                 task: str = DEFAULT_TASK, batch_size: int = 64,
                 query_prompt: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.model_name = model_name            # exposed so retriever caches can assert encoder identity
        self.task = task
        self.batch_size = batch_size
        self.query_prompt = query_prompt        # None -> e5 instruct format
        self.dim = self.model.get_sentence_embedding_dimension()

    def _encode(self, texts: list[str], show: bool) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        emb = self.model.encode(texts, batch_size=self.batch_size,
                                normalize_embeddings=True,
                                show_progress_bar=show,
                                convert_to_numpy=True)
        return emb.astype(np.float32)

    def encode_queries(self, queries: list[str], show: bool = False,
                       task: str | None = None) -> np.ndarray:
        # `task` overrides the default instruction per call (HippoRAG2 uses two:
        # query->fact and query->passage). The query_prompt convention ignores task.
        if self.query_prompt is not None:
            texts = [self.query_prompt + q for q in queries]
        else:
            texts = [_instruct(task or self.task, q) for q in queries]
        return self._encode(texts, show)

    def encode_passages(self, passages: list[str], show: bool = False) -> np.ndarray:
        # passages / entities / propositions are all encoded as raw text
        return self._encode(passages, show)
