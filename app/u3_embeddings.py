"""Embedding configurations used by U3T01.

Three production models plus two evaluation-only (deliberately wrong) E5 configurations:

* own_simcse           Perry-DLC/upy-u2t02-simcse (symmetric, 768-d, 64-token limit)
* multilingual_minilm  paraphrase-multilingual-MiniLM-L12-v2 (symmetric, 384-d)
* e5_correct           multilingual-e5-base, stored chunks = "passage: ", queries = "query: "
* e5_no_prefix         (evaluation only) no prefix on either side
* e5_swapped           (evaluation only) "query: " on chunks and "passage: " on queries
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from app.config import settings

PRODUCTION_MODELS = ["own_simcse", "multilingual_minilm", "e5_correct"]
EVAL_ONLY_MODELS = ["e5_no_prefix", "e5_swapped"]
ALL_MODELS = PRODUCTION_MODELS + EVAL_ONLY_MODELS

MODEL_CONFIG = {
    "own_simcse": {"model_id": settings.OWN_EMBEDDING_MODEL, "dimension": 768, "max_seq_length": 64},
    "multilingual_minilm": {"model_id": settings.SYMMETRIC_EMBEDDING_MODEL, "dimension": 384, "max_seq_length": 128},
    "e5_correct": {"model_id": settings.ASYMMETRIC_EMBEDDING_MODEL, "dimension": 768, "max_seq_length": 512},
    "e5_no_prefix": {"model_id": settings.ASYMMETRIC_EMBEDDING_MODEL, "dimension": 768, "max_seq_length": 512},
    "e5_swapped": {"model_id": settings.ASYMMETRIC_EMBEDDING_MODEL, "dimension": 768, "max_seq_length": 512},
}

MODEL_LABELS = {
    "own_simcse": "U2T02 SimCSE (own model, 768-d)",
    "multilingual_minilm": "Multilingual MiniLM (symmetric, 384-d)",
    "e5_correct": "Multilingual E5 base (passage:/query:, 768-d)",
    "e5_no_prefix": "E5 WRONG: no prefixes (evaluation only)",
    "e5_swapped": "E5 WRONG: prefixes swapped (evaluation only)",
}


def prefix_for(model_key: str, side: str) -> str:
    """Role prefix for a configuration. `side` is "document" (stored chunk) or "query"."""
    if side not in ("document", "query"):
        raise ValueError("side must be 'document' or 'query'")
    if model_key == "e5_correct":
        return "passage: " if side == "document" else "query: "
    if model_key == "e5_swapped":
        return "query: " if side == "document" else "passage: "
    return ""  # symmetric models and e5_no_prefix


def prepare_texts(texts, model_key: str, side: str):
    prefix = prefix_for(model_key, side)
    return [prefix + t for t in texts]


@lru_cache(maxsize=4)
def _load_model(model_id: str, max_seq_length: int):
    # Imported lazily so the API/tests can start without loading torch.
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        model_id,
        device=os.getenv("EMBEDDING_DEVICE", "cpu"),
        token=os.getenv("HF_TOKEN") or None,
    )
    model.max_seq_length = max_seq_length
    return model


def get_model(model_key: str):
    cfg = MODEL_CONFIG[model_key]
    return _load_model(cfg["model_id"], cfg["max_seq_length"])


def embed_texts(texts, model_key: str, side: str):
    if model_key not in MODEL_CONFIG:
        raise ValueError(f"Unknown model_key: {model_key}")
    cfg = MODEL_CONFIG[model_key]
    model = get_model(model_key)
    vectors = model.encode(
        prepare_texts(texts, model_key, side),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=32,
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    if vectors.shape[1] != cfg["dimension"]:
        raise ValueError(f"{model_key} returned {vectors.shape[1]} dimensions; expected {cfg['dimension']}")
    return vectors


def count_tokens(texts, model_key: str):
    """Token count of each text under the model's tokenizer (used to report truncation)."""
    model = get_model(model_key)
    tok = model.tokenizer
    return [len(tok(prepare_texts([t], model_key, "document")[0], add_special_tokens=True)["input_ids"]) for t in texts]
