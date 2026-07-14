from __future__ import annotations

from functools import lru_cache
import os
from typing import Sequence
import warnings

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

# Desativa caminho Xet/CAS por padrão para evitar 403 em ambientes bloqueados.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from sentence_transformers import CrossEncoder, SentenceTransformer

MODEL_BY_DOMAIN = {
    "entertainment": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "general": "sentence-transformers/all-MiniLM-L6-v2",
    "high_precision": "sentence-transformers/all-mpnet-base-v2",
}


def _compact_error_message(exc: Exception) -> str:
    message = str(exc).strip()
    if not message:
        return exc.__class__.__name__
    first_line = message.splitlines()[0].strip()
    if len(first_line) > 220:
        return first_line[:220] + "..."
    return first_line


def _emit_model_warning(message: str) -> None:
    if os.getenv("RAG_MODEL_WARNINGS", "false").strip().lower() in {"1", "true", "yes", "on"}:
        warnings.warn(message, RuntimeWarning)


def normalize_batch(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / (norms + 1e-12)


def _ensure_dimension(vectors: np.ndarray, expected_dim: int) -> np.ndarray:
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    current_dim = vectors.shape[1]
    if current_dim == expected_dim:
        return vectors.astype(np.float32)
    if current_dim > expected_dim:
        return vectors[:, :expected_dim].astype(np.float32)
    pad = np.zeros((vectors.shape[0], expected_dim - current_dim), dtype=np.float32)
    return np.hstack((vectors.astype(np.float32), pad))


class SafeEmbeddingModel:
    def __init__(
        self,
        model_name: str,
        expected_dim: int = 384,
        token: str | None = None,
        disable_xet: bool = True,
    ) -> None:
        self.model_name = model_name
        self.expected_dim = expected_dim
        self.token = token
        self.disable_xet = disable_xet
        self._st_model: SentenceTransformer | None = None
        self._fallback = HashingVectorizer(
            n_features=expected_dim,
            alternate_sign=False,
            norm=None,
            ngram_range=(1, 2),
        )
        self.using_fallback = False
        self._load()

    def _load(self) -> None:
        try:
            if self.disable_xet:
                os.environ["HF_HUB_DISABLE_XET"] = "1"
            try:
                model = SentenceTransformer(self.model_name, token=self.token)
            except TypeError:
                model = SentenceTransformer(self.model_name, use_auth_token=self.token)
            probe = model.encode(["healthcheck"], convert_to_numpy=True, show_progress_bar=False)
            _ensure_dimension(np.asarray(probe), self.expected_dim)
            self._st_model = model
            self.using_fallback = False
        except (OSError, RuntimeError, ValueError) as exc:
            self._st_model = None
            self.using_fallback = True
            _emit_model_warning(
                f"Falha ao carregar modelo de embedding '{self.model_name}'. "
                f"Usando fallback local HashingVectorizer ({self.expected_dim} dims). "
                f"Motivo: {_compact_error_message(exc)}",
            )

    def encode(
        self,
        texts: Sequence[str] | str,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        if isinstance(texts, str):
            text_list = [texts]
        else:
            text_list = list(texts)
        if self._st_model is not None:
            vectors = self._st_model.encode(
                text_list,
                convert_to_numpy=convert_to_numpy,
                show_progress_bar=show_progress_bar,
            )
            return _ensure_dimension(np.asarray(vectors), self.expected_dim)
        sparse_vectors = self._fallback.transform(text_list)
        return _ensure_dimension(np.asarray(sparse_vectors.toarray()), self.expected_dim)


class SafeReranker:
    def __init__(self, model_name: str, token: str | None = None, disable_xet: bool = True) -> None:
        self.model_name = model_name
        self.token = token
        self.disable_xet = disable_xet
        self._cross_encoder: CrossEncoder | None = None
        self.using_fallback = False
        self._load()

    def _load(self) -> None:
        try:
            if self.disable_xet:
                os.environ["HF_HUB_DISABLE_XET"] = "1"
            try:
                self._cross_encoder = CrossEncoder(self.model_name, token=self.token)
            except TypeError:
                self._cross_encoder = CrossEncoder(self.model_name, use_auth_token=self.token)
            self.using_fallback = False
        except (OSError, RuntimeError, ValueError) as exc:
            self._cross_encoder = None
            self.using_fallback = True
            _emit_model_warning(
                f"Falha ao carregar reranker '{self.model_name}'. "
                f"Usando reranker lexical local. Motivo: {_compact_error_message(exc)}",
            )

    @staticmethod
    def _lexical_score(query: str, doc: str) -> float:
        q_tokens = set(query.lower().split())
        d_tokens = set(doc.lower().split())
        if not q_tokens or not d_tokens:
            return 0.0
        inter = len(q_tokens.intersection(d_tokens))
        union = len(q_tokens.union(d_tokens))
        return float(inter / union)

    def predict(self, pairs: Sequence[Sequence[str]]) -> np.ndarray:
        if self._cross_encoder is not None:
            return np.asarray(self._cross_encoder.predict(pairs), dtype=np.float32)
        return np.asarray([self._lexical_score(p[0], p[1]) for p in pairs], dtype=np.float32)


@lru_cache(maxsize=1)
def get_embedding_model(
    model_name: str,
    expected_dim: int = 384,
    token: str | None = None,
    disable_xet: bool = True,
) -> SafeEmbeddingModel:
    return SafeEmbeddingModel(
        model_name=model_name,
        expected_dim=expected_dim,
        token=token,
        disable_xet=disable_xet,
    )


@lru_cache(maxsize=1)
def get_reranker(
    model_name: str, token: str | None = None, disable_xet: bool = True
) -> SafeReranker:
    return SafeReranker(model_name=model_name, token=token, disable_xet=disable_xet)
