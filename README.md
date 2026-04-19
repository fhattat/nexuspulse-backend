# NexusPulse AI

E-Commerce Analytics Platform with RAG & Dynamic Data Analysis.

## Features

- **CSV Upload & Analysis** — Upload e-commerce data, query with natural language
- **AI-Powered Q&A** — LangChain Pandas Agent converts questions to Pandas operations
- **RAG Pipeline** — Upload PDF documents, search with semantic similarity (ChromaDB)
- **Multi-Model Forecasting** — Prophet, SARIMA, Linear Trend with automatic comparison
- **Interactive Visualizations** — Plotly charts rendered in React frontend
- **Smart Query Router** — LLM classifies queries into summary/specific/forecast/rag

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | React 18 + Vite + Tailwind CSS + Plotly.js |
| Backend | FastAPI (Python 3.11) |
| LLM | Groq API (Llama-3.3-70b-versatile) |
| Orchestration | LangChain + Pandas Agent |
| Vector Store | ChromaDB (dev) / Supabase pgvector (prod) |
| Embeddings | all-MiniLM-L6-v2 |
| Forecasting | Prophet + SARIMA + Linear Trend |
| Deploy | Vercel (frontend) + Render (backend) |

## Quick Start

### Backend
```bash
cd nexuspulse-backend
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # Add your GROQ_API_KEY
uvicorn main:app --reload --port 8000
```

### Frontend
```bash
cd nexuspulse-frontend
npm install
npm run dev                       # Opens at localhost:5173
```

### Test
```bash
cd nexuspulse-backend
python test_backend.py            # Runs 17 integration tests
```

## API Endpoints

| Endpoint | Method | Phase | Description |
|---|---|---|---|
| `/api/health` | GET | 1 | Health check |
| `/api/upload` | POST | 1 | Upload CSV/PDF file |
| `/api/query` | POST | 2 | Natural language query |
| `/api/sessions` | GET | 1 | List sessions |
| `/api/rag/ingest` | POST | 4 | Ingest single PDF |
| `/api/rag/ingest-defaults` | POST | 4 | Ingest 3 default PDFs |
| `/api/rag/stats` | GET | 4 | RAG pipeline stats |
| `/api/forecast/run` | POST | 5 | Run multi-model forecast |
| `/api/forecast/models` | GET | 5 | List forecast models |
| `/docs` | GET | - | Swagger UI |

## Project Structure

```
nexuspulse-backend/
├── main.py
├── requirements.txt
├── Dockerfile
├── render.yaml
├── test_backend.py
├── app/
│   ├── core/config.py
│   ├── models/schemas.py
│   ├── routers/
│   │   ├── upload.py          # Phase 1
│   │   ├── query.py           # Phase 2
│   │   ├── rag.py             # Phase 4
│   │   └── forecast.py        # Phase 5
│   └── services/
│       ├── session_manager.py # Phase 1
│       ├── query_router.py    # Phase 2
│       ├── pandas_agent.py    # Phase 2
│       ├── visualizer.py      # Phase 2
│       ├── rag_pipeline.py    # Phase 4
│       └── forecaster.py      # Phase 5
└── data/                      # Place PDFs here for auto-ingest
```

## Deployment

### Backend (Render)
1. Push to GitHub
2. Connect repo to Render
3. Set environment variable: `GROQ_API_KEY`
4. Deploy (uses `render.yaml`)

### Frontend (Vercel)
1. Push frontend to GitHub
2. Import to Vercel
3. Update `vercel.json` with your Render URL
4. Deploy
