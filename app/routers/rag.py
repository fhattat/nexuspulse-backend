"""NexusPulse AI - RAG Router

Endpoints for document ingestion and RAG pipeline management.
"""

import os
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel

from app.services.rag_pipeline import rag_pipeline
from app.core.config import settings


router = APIRouter(prefix="/api/rag", tags=["rag"])


# ── Response Models ──────────────────────────────────────
class IngestResponse(BaseModel):
    results: list[dict]
    total_chunks: int
    message: str


class RAGStatsResponse(BaseModel):
    initialized: bool
    ingested_files: list[str]
    total_chunks: int
    persist_directory: str


# ── Endpoints ────────────────────────────────────────────
@router.post("/ingest", response_model=IngestResponse)
async def ingest_pdf(file: UploadFile = File(...)):
    """Upload and ingest a single PDF into the RAG pipeline."""

    filename = file.filename or "document.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    # Save uploaded file
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    save_path = upload_dir / filename

    content = await file.read()
    save_path.write_bytes(content)

    # Ingest
    result = rag_pipeline.ingest_pdf(str(save_path))
    stats = rag_pipeline.get_stats()

    return IngestResponse(
        results=[result],
        total_chunks=stats["total_chunks"],
        message=f"Ingested {filename}: {result['chunks']} chunks created"
        if result["status"] == "success"
        else f"Failed: {result['status']}",
    )


@router.post("/ingest-defaults", response_model=IngestResponse)
async def ingest_default_documents():
    """Ingest the 3 default NexusPulse PDF documents.

    Looks for PDFs in the uploads/ and data/ directories.
    """
    search_dirs = [
        Path(settings.UPLOAD_DIR),
        Path("data"),
        Path("."),
    ]

    default_files = [
        "return_cancellation_policy.pdf",
        "regional_sales_strategy.pdf",
        "product_inventory_guide.pdf",
    ]

    found_paths = []
    for filename in default_files:
        for dir_path in search_dirs:
            candidate = dir_path / filename
            if candidate.exists():
                found_paths.append(str(candidate))
                break

    if not found_paths:
        raise HTTPException(
            status_code=404,
            detail=f"No default PDF documents found. "
                   f"Place these files in uploads/ or data/ directory: {default_files}"
        )

    results = rag_pipeline.ingest_multiple(found_paths)
    stats = rag_pipeline.get_stats()

    success_count = sum(1 for r in results if r["status"] == "success")
    total_chunks = sum(r["chunks"] for r in results)

    return IngestResponse(
        results=results,
        total_chunks=stats["total_chunks"],
        message=f"Ingested {success_count}/{len(found_paths)} documents, "
                f"{total_chunks} total chunks created",
    )


@router.get("/stats", response_model=RAGStatsResponse)
async def get_rag_stats():
    """Get RAG pipeline statistics."""
    stats = rag_pipeline.get_stats()
    return RAGStatsResponse(**stats)


@router.post("/reset")
async def reset_rag():
    """Reset the RAG pipeline (clear all ingested documents)."""
    rag_pipeline.reset()
    return {"message": "RAG pipeline reset successfully"}
