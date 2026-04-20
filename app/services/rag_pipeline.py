"""NexusPulse AI - RAG Pipeline Service

Retrieval-Augmented Generation pipeline for document-based Q&A.

Flow:
  1. PDF Upload → Extract text (PyPDF)
  2. Chunk text (RecursiveCharacterTextSplitter)
  3. Embed chunks (sentence-transformers / all-MiniLM-L6-v2)
  4. Store in ChromaDB (persistent local store)
  5. Query → Semantic search → Top-K chunks → LLM answer

Supported documents:
  - return_cancellation_policy.pdf
  - regional_sales_strategy.pdf
  - product_inventory_guide.pdf
"""

import os
from pathlib import Path
from typing import Optional

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
try:
    from chromadb.utils import embedding_functions as chroma_ef
except Exception:
    chroma_ef = None

from app.core.config import settings


# ── RAG Answer Prompt ────────────────────────────────────
RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a knowledgeable assistant for NexusPulse e-commerce platform.
Answer the user's question based ONLY on the provided context from company documents.

Rules:
1. Use only information from the context below. Do not make up information.
2. If the context doesn't contain enough information, say so clearly.
3. Quote specific numbers, dates, and policies when available.
4. Structure your answer clearly with key points.
5. If the question is in Turkish, respond in Turkish. If in English, respond in English.

Context from company documents:
---
{context}
---

Source documents used: {sources}"""),
    ("human", "{question}")
])


class RAGPipeline:
    """Manages document ingestion, vector storage, and retrieval-augmented QA."""

    def __init__(self):
        self._vectorstore: Optional[Chroma] = None
        self._embeddings = None
        self._llm = None
        self._initialized = False
        self._ingested_files: list[str] = []

        self._persist_dir = Path(settings.CHROMA_PERSIST_DIR)
        self._persist_dir.mkdir(parents=True, exist_ok=True)

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ──────────────────────────────────────────────────────
    # Properties (lazy initialization)
    # ──────────────────────────────────────────────────────
    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        if self._embeddings is None:
            self._embeddings = HuggingFaceEmbeddings(
                model_name="all-MiniLM-L6-v2",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._embeddings

    @property
    def _chroma_embedding_fn(self):
        """Lightweight alternative: ChromaDB default embedding (no torch needed)."""
        if chroma_ef is not None:
            try:
                return chroma_ef.DefaultEmbeddingFunction()
            except Exception:
                pass
        return None

    @property
    def llm(self) -> ChatGroq:
        if self._llm is None:
            self._llm = ChatGroq(
                api_key=settings.GROQ_API_KEY,
                model_name=settings.GROQ_MODEL_NAME,
                temperature=0.1,
                max_tokens=1500,
            )
        return self._llm

    @property
    def vectorstore(self) -> Optional[Chroma]:
        return self._vectorstore

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def ingested_files(self) -> list[str]:
        return self._ingested_files.copy()

    # ──────────────────────────────────────────────────────
    # Document Ingestion
    # ──────────────────────────────────────────────────────
    def ingest_pdf(self, pdf_path: str) -> dict:
        """Load a PDF, chunk it, embed it, and add to ChromaDB.

        Returns:
            {"filename": str, "pages": int, "chunks": int, "status": str}
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            return {"filename": str(pdf_path), "pages": 0, "chunks": 0,
                    "status": f"File not found: {pdf_path}"}

        filename = pdf_path.name

        # Skip if already ingested
        if filename in self._ingested_files:
            return {"filename": filename, "pages": 0, "chunks": 0,
                    "status": "Already ingested"}

        try:
            # Step 1: Load PDF
            loader = PyPDFLoader(str(pdf_path))
            pages = loader.load()

            # Add source metadata
            for page in pages:
                page.metadata["source"] = filename
                page.metadata["doc_type"] = self._classify_doc(filename)

            # Step 2: Split into chunks
            chunks = self._splitter.split_documents(pages)

            # Step 3: Add to vector store
            if self._vectorstore is None:
                self._vectorstore = Chroma.from_documents(
                    documents=chunks,
                    embedding=self.embeddings,
                    persist_directory=str(self._persist_dir),
                    collection_name="nexuspulse_docs",
                )
            else:
                self._vectorstore.add_documents(chunks)

            self._ingested_files.append(filename)
            self._initialized = True

            print(f"[RAG] Ingested: {filename} → {len(pages)} pages, {len(chunks)} chunks")

            return {
                "filename": filename,
                "pages": len(pages),
                "chunks": len(chunks),
                "status": "success",
            }

        except Exception as e:
            error_msg = f"Ingestion error: {str(e)}"
            print(f"[RAG] {error_msg}")
            return {"filename": filename, "pages": 0, "chunks": 0,
                    "status": error_msg}

    def ingest_multiple(self, pdf_paths: list[str]) -> list[dict]:
        """Ingest multiple PDFs at once."""
        results = []
        for path in pdf_paths:
            result = self.ingest_pdf(path)
            results.append(result)
        return results

    # ──────────────────────────────────────────────────────
    # Querying
    # ──────────────────────────────────────────────────────
    async def query(self, question: str, top_k: int = 5) -> dict:
        """Search documents and generate an answer using LLM.

        Returns:
            {
                "answer": str,
                "sources": list[dict],  # source docs with metadata
                "chunks_found": int,
                "success": bool
            }
        """
        if not self._initialized or self._vectorstore is None:
            return {
                "answer": "RAG Pipeline is not initialized. No documents have been "
                          "ingested yet. Please upload PDF documents first.",
                "sources": [],
                "chunks_found": 0,
                "success": False,
            }

        try:
            # Step 1: Semantic search
            results = self._vectorstore.similarity_search_with_score(
                question, k=top_k
            )

            if not results:
                return {
                    "answer": "No relevant information found in the documents.",
                    "sources": [],
                    "chunks_found": 0,
                    "success": True,
                }

            # Step 2: Build context from top results
            context_parts = []
            sources = []
            seen_sources = set()

            for doc, score in results:
                context_parts.append(doc.page_content)
                src = doc.metadata.get("source", "Unknown")
                if src not in seen_sources:
                    sources.append({
                        "filename": src,
                        "doc_type": doc.metadata.get("doc_type", "unknown"),
                        "page": doc.metadata.get("page", 0),
                        "relevance_score": round(float(score), 4),
                    })
                    seen_sources.add(src)

            context = "\n\n---\n\n".join(context_parts)
            source_names = ", ".join(seen_sources)

            # Step 3: Generate answer with LLM
            chain = RAG_PROMPT | self.llm
            response = await chain.ainvoke({
                "context": context,
                "sources": source_names,
                "question": question,
            })

            return {
                "answer": response.content,
                "sources": sources,
                "chunks_found": len(results),
                "success": True,
            }

        except Exception as e:
            error_msg = f"RAG query error: {str(e)}"
            print(f"[RAG] {error_msg}")
            return {
                "answer": error_msg,
                "sources": [],
                "chunks_found": 0,
                "success": False,
            }

    # ──────────────────────────────────────────────────────
    # Utilities
    # ──────────────────────────────────────────────────────
    @staticmethod
    def _classify_doc(filename: str) -> str:
        """Classify document type from filename."""
        name = filename.lower()
        if "return" in name or "cancellation" in name or "policy" in name:
            return "return_policy"
        elif "sales" in name or "strategy" in name or "regional" in name:
            return "sales_strategy"
        elif "product" in name or "inventory" in name or "guide" in name:
            return "product_guide"
        return "general"

    def get_stats(self) -> dict:
        """Return pipeline statistics."""
        chunk_count = 0
        if self._vectorstore is not None:
            try:
                collection = self._vectorstore._collection
                chunk_count = collection.count()
            except Exception:
                pass

        return {
            "initialized": self._initialized,
            "ingested_files": self._ingested_files,
            "total_chunks": chunk_count,
            "persist_directory": str(self._persist_dir),
        }

    def reset(self):
        """Clear the vector store and reset state."""
        if self._vectorstore is not None:
            try:
                self._vectorstore.delete_collection()
            except Exception:
                pass
        self._vectorstore = None
        self._initialized = False
        self._ingested_files.clear()
        print("[RAG] Pipeline reset")


# Singleton
rag_pipeline = RAGPipeline()
