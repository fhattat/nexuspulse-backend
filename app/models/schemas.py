"""NexusPulse AI - Pydantic Models (Request/Response Schemas)"""

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


# ============================================================
# Upload Models
# ============================================================
class FileInfo(BaseModel):
    filename: str
    file_type: str
    size_bytes: int
    columns: list[str] = []
    row_count: int = 0


class UploadResponse(BaseModel):
    session_id: str
    file_info: FileInfo
    message: str = "File uploaded and processed successfully"


# ============================================================
# Query Models
# ============================================================
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="Natural language query")
    session_id: str = Field(..., description="Session ID from file upload")


class KPI(BaseModel):
    label: str
    value: str
    change: Optional[str] = None
    trend: Optional[str] = None  # "up", "down", "stable"


class ChartData(BaseModel):
    chart_type: str  # "line", "bar", "pie", "scatter", "grouped_bar"
    title: str
    plotly_json: dict  # Full Plotly figure JSON


class TableData(BaseModel):
    title: str
    headers: list[str]
    rows: list[list[str]]


class QueryResponse(BaseModel):
    query_type: str  # "summary", "specific_query", "forecast", "rag_query"
    text: str
    charts: list[ChartData] = []
    kpis: list[KPI] = []
    tables: list[TableData] = []
    processing_time: float = 0.0


# ============================================================
# Session Models
# ============================================================
class SessionInfo(BaseModel):
    session_id: str
    filename: str
    file_type: str
    created_at: datetime
    row_count: int = 0
    columns: list[str] = []


# ============================================================
# Health Check
# ============================================================
class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"
    environment: str = "development"
