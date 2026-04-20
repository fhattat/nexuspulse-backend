# NexusPulse AI — Backend

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat&logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3-1C3C3C?style=flat)
![Groq](https://img.shields.io/badge/Groq-Llama--3.3--70b-F55036?style=flat)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.4-FF6B35?style=flat)
![Railway](https://img.shields.io/badge/Deploy-Railway-0B0D0E?style=flat&logo=railway&logoColor=white)

**E-Commerce Analytics Platform powered by RAG & Dynamic Data Analysis**

[Live API](https://web-production-df3c8.up.railway.app) · [Frontend](https://nexuspulse-frontend.vercel.app) · [API Docs](https://web-production-df3c8.up.railway.app/docs)

</div>

---

## Overview

NexusPulse AI is a full-stack AI analytics platform that allows users to upload e-commerce datasets (CSV/PDF) and query them using natural language. The backend processes queries through an intelligent routing system, delegating to the appropriate analysis engine: a **LangChain Pandas Agent** for data queries, a **RAG Pipeline** for document-based Q&A, or a **multi-model Forecasting Engine** for future predictions.

## Architecture

```
User Query
    │
    ▼
Query Router (Groq LLM)
    │
    ├──▶ summary        → Pandas Agent → Visualizer → LLM Summary
    ├──▶ specific_query → Pandas Agent → Visualizer
    ├──▶ forecast       → Forecaster (SARIMA + Linear Trend) → Visualizer
    └──▶ rag_query      → ChromaDB Vector Search → LLM Answer
```

## Tech Stack

| Layer | Technology |
|---|---|
| Web Framework | FastAPI 0.115 |
| LLM Engine | Groq API (Llama-3.3-70b-versatile) |
| Orchestration | LangChain 0.3 |
| Data Analysis | LangChain Pandas Agent |
| Vector Store | ChromaDB 0.4 |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| PDF Processing | PyPDF |
| Visualization | Plotly (JSON output) |
| Forecasting | SARIMA + Linear Trend (statsmodels) |
| Deployment | Railway |

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Health check |
| `POST` | `/api/upload` | Upload CSV/PDF file |
| `GET` | `/api/sessions` | List active sessions |
| `GET` | `/api/sessions/{id}` | Get session details |
| `DELETE` | `/api/sessions/{id}` | Delete session |
| `POST` | `/api/query` | Natural language query |
| `POST` | `/api/rag/ingest` | Ingest PDF document |
| `POST` | `/api/rag/ingest-defaults` | Ingest default PDFs |
| `GET` | `/api/rag/stats` | RAG pipeline statistics |
| `POST` | `/api/rag/reset` | Reset RAG pipeline |
| `POST` | `/api/forecast/run` | Run multi-model forecast |
| `GET` | `/api/forecast/models` | List available models |

## Query Types

The `POST /api/query` endpoint automatically classifies queries into four types:

```json
{
  "query": "Which product has the most cancellations?",
  "session_id": "abc123"
}
```

| Type | Description | Example |
|---|---|---|
| `summary` | Executive overview with KPIs and charts | *"Generate an executive summary"* |
| `specific_query` | Data filtering, aggregation, comparison | *"Show revenue by region"* |
| `forecast` | Future predictions with confidence intervals | *"Sales forecast for next 6 months"* |
| `rag_query` | Document-based Q&A from uploaded PDFs | *"What is the return policy?"* |

**Response structure:**
```json
{
  "query_type": "specific_query",
  "text": "Smart Watch has the highest cancellation count...",
  "charts": [{ "chart_type": "bar", "title": "...", "plotly_json": {} }],
  "kpis": [{ "label": "Total Revenue", "value": "$943,689" }],
  "tables": [{ "title": "...", "headers": [], "rows": [] }],
  "processing_time": 3.42
}
```

## Project Structure

```
nexuspulse-backend/
├── main.py                        # FastAPI entry point + startup events
├── requirements.txt               # Python dependencies
├── Procfile                       # Railway start command
├── runtime.txt                    # Python version pin
├── test_backend.py                # Full integration test suite
├── DEPLOY_GUIDE.md                # Deployment documentation
├── data/                          # Default PDF documents (auto-ingested)
│   ├── return_cancellation_policy.pdf
│   ├── regional_sales_strategy.pdf
│   └── product_inventory_guide.pdf
└── app/
    ├── core/config.py             # Pydantic settings
    ├── models/schemas.py          # Request/Response schemas
    ├── routers/
    │   ├── upload.py              # File upload endpoints
    │   ├── query.py               # Query processing pipeline
    │   ├── rag.py                 # RAG management endpoints
    │   └── forecast.py            # Forecasting endpoints
    └── services/
        ├── session_manager.py     # In-memory session store
        ├── query_router.py        # LLM query classifier
        ├── pandas_agent.py        # LangChain Pandas Agent
        ├── visualizer.py          # Plotly chart generator
        ├── rag_pipeline.py        # PDF ingestion + vector search
        └── forecaster.py          # Multi-model forecasting engine
```

## Local Development

```bash
# Clone and setup
git clone https://github.com/fhattat/nexuspulse-backend
cd nexuspulse-backend
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Add your GROQ_API_KEY to .env

# Place PDF documents in data/ folder

# Run
uvicorn main:app --reload --port 8000
```

API docs: `http://localhost:8000/docs`

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | ✅ | Get free at [console.groq.com](https://console.groq.com) |
| `GROQ_MODEL_NAME` | — | Default: `llama-3.3-70b-versatile` |
| `APP_ENV` | — | `development` or `production` |
| `CORS_ORIGINS` | — | Allowed frontend URLs |

## Dataset

The platform was developed and tested with the **NexusPulse E-Commerce Dataset**:

- 1,000 transactions · 24 months (Jan 2024 – Dec 2025)
- 5 product categories: Robot Vacuum, VR Headset, Wireless Earbuds, Smart Watch, Smart Speaker
- 5 regions: Latin America, Middle East, Europe, Asia Pacific, North America
- Total revenue: ~$943,689 USD

## RAG Documents

Three company documents auto-ingested at startup (29 total chunks):

| Document | Pages | Topics |
|---|---|---|
| Return & Cancellation Policy | 3 | Return windows, regional rules, refund process |
| Regional Sales Strategy | 5 | Market targets, pricing, KPIs |
| Product & Inventory Guide | 5 | Specs, warranty, stock thresholds |

## Forecasting Models

| Model | MAE | Notes |
|---|---|---|
| Linear Trend | ~$3,391 | Best performer on this dataset |
| SARIMA (1,1,1)(1,0,1,12) | ~$6,203 | Classical time series |

Best model selected automatically based on lowest MAE.

## Running Tests

```bash
pip install requests
python test_backend.py
```

## Author

**Dr. Fatih Hattatoğlu**  
GitHub: [@fhattat](https://github.com/fhattat) · Medium: [@fhattat](https://medium.com/@fhattat)

---

<div align="center">
Built with FastAPI · LangChain · Groq · ChromaDB · Plotly · Railway
</div>
