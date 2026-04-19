"""NexusPulse AI - Main Application Entry Point

FastAPI backend for e-commerce analytics with:
  - CSV/PDF file upload and session management
  - Natural language query routing (LLM-powered)
  - Pandas Agent for data analysis
  - Plotly visualization engine
  - RAG pipeline for document Q&A (Phase 4)
  - Forecasting module (Phase 5)
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.models.schemas import HealthResponse
from app.routers import upload, query
from app.routers import rag as rag_router
from app.routers import forecast as forecast_router

# ==============================================================
# App Initialization
# ==============================================================
app = FastAPI(
    title="NexusPulse AI",
    description="E-Commerce Analytics Platform with RAG & Dynamic Data Analysis",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==============================================================
# Routers
# ==============================================================
app.include_router(upload.router)
app.include_router(query.router)
app.include_router(rag_router.router)
app.include_router(forecast_router.router)


# ==============================================================
# Root & Health
# ==============================================================
@app.get("/", tags=["root"])
async def root():
    return {
        "name": "NexusPulse AI",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/api/health", response_model=HealthResponse, tags=["health"])
async def health_check():
    return HealthResponse(
        status="ok",
        version="1.0.0",
        environment=settings.APP_ENV,
    )


# ==============================================================
# Startup Events
# ==============================================================
@app.on_event("startup")
async def startup_event():
    print("=" * 60)
    print("  NexusPulse AI - Starting up...")
    print(f"  Environment: {settings.APP_ENV}")
    print(f"  Groq Model:  {settings.GROQ_MODEL_NAME}")
    print(f"  Upload Dir:  {settings.UPLOAD_DIR}")
    print(f"  CORS:        {settings.cors_origins_list}")
    print("=" * 60)

    # Auto-ingest default PDF documents if found
    from app.services.rag_pipeline import rag_pipeline
    from pathlib import Path

    default_pdfs = [
        "return_cancellation_policy.pdf",
        "regional_sales_strategy.pdf",
        "product_inventory_guide.pdf",
    ]

    search_dirs = [Path(settings.UPLOAD_DIR), Path("data"), Path(".")]

    found = 0
    for filename in default_pdfs:
        for dir_path in search_dirs:
            candidate = dir_path / filename
            if candidate.exists():
                result = rag_pipeline.ingest_pdf(str(candidate))
                if result["status"] == "success":
                    found += 1
                break

    if found > 0:
        stats = rag_pipeline.get_stats()
        print(f"  [RAG] Auto-ingested {found} PDF(s), {stats['total_chunks']} chunks")
    else:
        print("  [RAG] No default PDFs found. Use /api/rag/ingest to upload.")
