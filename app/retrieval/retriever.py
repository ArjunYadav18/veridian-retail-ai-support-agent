"""Dual-configuration retriever: Hybrid (ChromaDB + BM25 + RRF + Cross-Ref) & Dense-Only Baseline.

Both configurations persist to disk under `chroma_dir` (no re-ingestion on restart):
- `hybrid_section`: section/table-aware chunks, ChromaDB dense + BM25Okapi lexical + RRF + cross-ref expansion
- `dense_fixed`:    fixed-size chunks, ChromaDB dense-only cosine similarity
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi

from app.ingestion.chunker import DocumentChunk
from app.retrieval.embeddings import Embedder, SentenceTransformerEmbedder

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.#][a-z0-9]+)*", re.IGNORECASE)


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass
class RetrievedChunk:
    """Single retrieved passage with provenance metadata and scoring details."""

    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any]
    dense_rank: int | None = None
    bm25_rank: int | None = None
    via_cross_ref: bool = False
    cross_ref_from: str | None = None

    @property
    def doc_id(self) -> str:
        return str(self.metadata["doc_id"])

    @property
    def section(self) -> str:
        return str(self.metadata["section"])

    @property
    def page(self) -> int:
        return int(self.metadata["page"])


class RetrievalStore:
    """Persistent ChromaDB + BM25 retrieval store for one named retrieval configuration."""

    def __init__(
        self,
        chroma_dir: Path | str,
        collection_name: str,
        embedder: Embedder,
        mode: str = "hybrid",  # "hybrid" or "dense"
        rrf_k: int = 60,
        enable_cross_ref: bool = True,
    ) -> None:
        self.chroma_dir = Path(chroma_dir)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedder = embedder
        self.mode = mode
        self.rrf_k = rrf_k
        self.enable_cross_ref = enable_cross_ref
        self._lock = threading.RLock()

        self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # Persisted BM25 chunk corpus mirror (for instant restart without re-ingestion)
        self._bm25_path = self.chroma_dir / f"{collection_name}_bm25.jsonl"
        self._records_by_id: dict[str, dict[str, Any]] = {}
        self._ordered_ids: list[str] = []
        self._bm25: BM25Okapi | None = None
        self._load_bm25_from_disk()

    def count(self) -> int:
        with self._lock:
            return int(self._collection.count())

    def close(self) -> None:
        """Release underlying ChromaDB system handles (helpful on Windows cleanup)."""
        with self._lock:
            system = getattr(self._client, "_system", None)
            if system is not None and hasattr(system, "stop"):
                try:
                    system.stop()
                except Exception:
                    pass

    def _load_bm25_from_disk(self) -> None:
        """Load persisted BM25 records from JSONL (or bootstrap from ChromaDB if JSONL missing)."""
        with self._lock:
            self._records_by_id.clear()
            if self._bm25_path.exists():
                with self._bm25_path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        rec = json.loads(line)
                        self._records_by_id[rec["chunk_id"]] = rec
            elif self._collection.count() > 0:
                existing = self._collection.get(include=["documents", "metadatas"])
                for cid, doc_text, meta in zip(
                    existing["ids"], existing["documents"], existing["metadatas"]
                ):
                    self._records_by_id[cid] = {
                        "chunk_id": cid,
                        "text": doc_text,
                        "metadata": meta,
                    }
                self._persist_bm25_to_disk()
            self._rebuild_bm25_index()

    def _persist_bm25_to_disk(self) -> None:
        tmp_path = self._bm25_path.with_suffix(".jsonl.tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            for cid in sorted(self._records_by_id.keys()):
                fh.write(json.dumps(self._records_by_id[cid], ensure_ascii=False) + "\n")
        tmp_path.replace(self._bm25_path)

    def _rebuild_bm25_index(self) -> None:
        self._ordered_ids = sorted(self._records_by_id.keys())
        if not self._ordered_ids:
            self._bm25 = None
            return
        tokenized_corpus = [
            _tokenize(self._records_by_id[cid]["text"]) for cid in self._ordered_ids
        ]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def upsert_document_chunks(self, doc_id: str, chunks: list[DocumentChunk]) -> int:
        """Atomically replace all chunks for `doc_id` in ChromaDB and BM25 index.

        Computes embeddings BEFORE deleting stale chunks so an embedding failure
        never leaves an inconsistent partially-deleted index.
        """
        with self._lock:
            if not chunks:
                existing = self._collection.get(where={"doc_id": doc_id})
                if existing and existing.get("ids"):
                    self._collection.delete(ids=existing["ids"])
                    for old_id in existing["ids"]:
                        self._records_by_id.pop(old_id, None)
                self._persist_bm25_to_disk()
                self._rebuild_bm25_index()
                return 0

            ids = [c.chunk_id for c in chunks]
            texts = [c.text for c in chunks]
            metadatas = [c.to_metadata() for c in chunks]
            # Compute embeddings first so any error aborts before mutating Chroma/BM25
            embeddings = self.embedder.embed_documents(texts)

            existing = self._collection.get(where={"doc_id": doc_id})
            if existing and existing.get("ids"):
                self._collection.delete(ids=existing["ids"])
                for old_id in existing["ids"]:
                    self._records_by_id.pop(old_id, None)

            self._collection.upsert(
                ids=ids,
                documents=texts,
                metadatas=metadatas,
                embeddings=embeddings,
            )

            for cid, text, meta in zip(ids, texts, metadatas):
                self._records_by_id[cid] = {
                    "chunk_id": cid,
                    "text": text,
                    "metadata": meta,
                }

            self._persist_bm25_to_disk()
            self._rebuild_bm25_index()
            return len(chunks)

    def _dense_search(self, query: str, n_results: int) -> list[tuple[str, float, str, dict[str, Any]]]:
        total = self._collection.count()
        if total == 0:
            return []
        k = min(n_results, total)
        q_emb = self.embedder.embed_query(query)
        res = self._collection.query(
            query_embeddings=[q_emb],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        out: list[tuple[str, float, str, dict[str, Any]]] = []
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        for cid, doc_text, meta, dist in zip(ids, docs, metas, dists):
            # Chroma cosine distance = 1 - cosine_similarity
            sim = max(0.0, 1.0 - float(dist))
            out.append((cid, sim, doc_text, meta))
        return out

    def _bm25_search(self, query: str, n_results: int) -> list[tuple[str, float]]:
        if self._bm25 is None or not self._ordered_ids:
            return []
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(
            ((self._ordered_ids[i], float(s)) for i, s in enumerate(scores) if s > 0.0),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:n_results]

    def _expand_cross_references(
        self,
        results: list[RetrievedChunk],
        max_expansions: int = 4,
    ) -> list[RetrievedChunk]:
        """Fetch chunks explicitly referenced via 'DOC-ID#section' in top retrieved passages."""
        existing_ids = {r.chunk_id for r in results}
        expanded: list[RetrievedChunk] = []
        added = 0

        for item in results:
            if added >= max_expansions:
                break
            refs_raw = str(item.metadata.get("referenced_clauses") or "").strip()
            if not refs_raw:
                continue
            for ref in [r.strip() for r in refs_raw.split(";") if "#" in r]:
                if added >= max_expansions:
                    break
                target_doc, target_sec = ref.split("#", 1)
                # Find matching chunks in our local metadata index (same lock held by caller)
                for cid, rec in self._records_by_id.items():
                    if cid in existing_ids:
                        continue
                    meta = rec["metadata"]
                    if str(meta.get("doc_id")) == target_doc and str(meta.get("section")) == target_sec:
                        existing_ids.add(cid)
                        expanded.append(
                            RetrievedChunk(
                                chunk_id=cid,
                                text=rec["text"],
                                # Slightly discounted score relative to referring passage
                                score=round(item.score * 0.85, 6),
                                metadata=meta,
                                via_cross_ref=True,
                                cross_ref_from=f"{item.doc_id}#{item.section}",
                            )
                        )
                        added += 1
                        if added >= max_expansions:
                            break

        return results + expanded

    def search(
        self,
        query: str,
        top_k: int = 8,
        expand_cross_refs: bool | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k chunks using either hybrid RRF or dense-only search."""
        with self._lock:
            if self._collection.count() == 0:
                return []

            use_cross_ref = self.enable_cross_ref if expand_cross_refs is None else expand_cross_refs

            if self.mode == "dense":
                dense_hits = self._dense_search(query, n_results=top_k)
                results = [
                    RetrievedChunk(
                        chunk_id=cid,
                        text=text,
                        score=round(sim, 6),
                        metadata=meta,
                        dense_rank=rank,
                    )
                    for rank, (cid, sim, text, meta) in enumerate(dense_hits, start=1)
                ]
                return self._expand_cross_references(results) if use_cross_ref else results

            # Hybrid mode: Dense + BM25 fused with Reciprocal Rank Fusion (RRF)
            pool_size = max(top_k * 3, 20)
            dense_hits = self._dense_search(query, n_results=pool_size)
            bm25_hits = self._bm25_search(query, n_results=pool_size)

            rrf_scores: dict[str, float] = {}
            dense_ranks: dict[str, int] = {}
            bm25_ranks: dict[str, int] = {}
            payloads: dict[str, tuple[str, dict[str, Any]]] = {}

            for rank, (cid, _sim, text, meta) in enumerate(dense_hits, start=1):
                dense_ranks[cid] = rank
                payloads[cid] = (text, meta)
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

            for rank, (cid, _bscore) in enumerate(bm25_hits, start=1):
                bm25_ranks[cid] = rank
                if cid not in payloads and cid in self._records_by_id:
                    rec = self._records_by_id[cid]
                    payloads[cid] = (rec["text"], rec["metadata"])
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

            ranked_ids = sorted(rrf_scores.keys(), key=lambda c: rrf_scores[c], reverse=True)[:top_k]
            results = [
                RetrievedChunk(
                    chunk_id=cid,
                    text=payloads[cid][0],
                    score=round(rrf_scores[cid], 6),
                    metadata=payloads[cid][1],
                    dense_rank=dense_ranks.get(cid),
                    bm25_rank=bm25_ranks.get(cid),
                )
                for cid in ranked_ids
                if cid in payloads
            ]

            if use_cross_ref:
                results = self._expand_cross_references(results)
            return results


def build_hybrid_store(
    chroma_dir: Path | str,
    embedder: Embedder | None = None,
    embedding_model: str = "BAAI/bge-small-en-v1.5",
) -> RetrievalStore:
    """Config B: Section/table-aware + BAAI/bge-small-en-v1.5 + ChromaDB + BM25 RRF + Cross-Ref."""
    emb = embedder or SentenceTransformerEmbedder(embedding_model)
    return RetrievalStore(
        chroma_dir=chroma_dir,
        collection_name="veridian_hybrid_section",
        embedder=emb,
        mode="hybrid",
        rrf_k=60,
        enable_cross_ref=True,
    )


def build_dense_baseline_store(
    chroma_dir: Path | str,
    embedder: Embedder | None = None,
    embedding_model: str = "all-MiniLM-L6-v2",
) -> RetrievalStore:
    """Config A: Fixed-size chunks + all-MiniLM-L6-v2 + Dense-only ChromaDB (no BM25, no cross-ref)."""
    emb = embedder or SentenceTransformerEmbedder(embedding_model)
    return RetrievalStore(
        chroma_dir=chroma_dir,
        collection_name="veridian_dense_fixed",
        embedder=emb,
        mode="dense",
        enable_cross_ref=False,
    )
