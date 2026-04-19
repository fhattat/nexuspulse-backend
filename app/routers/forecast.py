"""NexusPulse AI - Forecast Router

Direct forecast endpoints for fine-grained control over
forecasting parameters and model selection.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional

from app.services.session_manager import session_manager
from app.services.forecaster import forecaster
from app.services.visualizer import visualizer

router = APIRouter(prefix="/api/forecast", tags=["forecast"])


# ── Request/Response Models ──────────────────────────────
class ForecastRequest(BaseModel):
    session_id: str
    periods: int = Field(default=3, ge=1, le=12, description="Months to forecast")
    product_category: Optional[str] = Field(default=None, description="Filter by product")


class ForecastResponse(BaseModel):
    best_model: str
    results: dict
    comparison: list[dict]
    historical_months: int
    forecast_months: int
    product_filter: Optional[str]


# ── Endpoints ────────────────────────────────────────────
@router.post("/run", response_model=ForecastResponse)
async def run_forecast(request: ForecastRequest):
    """Run multi-model forecast on uploaded data."""

    df = session_manager.get_dataframe(request.session_id)
    if df is None:
        raise HTTPException(status_code=404, detail="Session not found or no data available")

    # Validate product category
    if request.product_category:
        valid = df["Product_Category"].unique().tolist()
        if request.product_category not in valid:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid product category. Valid options: {valid}"
            )

    result = forecaster.forecast_all(
        df,
        periods=request.periods,
        product_category=request.product_category,
    )

    return ForecastResponse(
        best_model=result["best_model"],
        results=result["results"],
        comparison=result["comparison"],
        historical_months=len(result["historical"]),
        forecast_months=request.periods,
        product_filter=request.product_category,
    )


@router.get("/models")
async def list_models():
    """List available forecasting models and their status."""
    return {
        "models": [
            {
                "name": "Prophet",
                "available": forecaster._prophet_available,
                "description": "Facebook/Meta Prophet - best for seasonal + trend",
            },
            {
                "name": "SARIMA",
                "available": forecaster._statsmodels_available,
                "description": "Seasonal ARIMA - classical time series method",
            },
            {
                "name": "Linear Trend",
                "available": True,
                "description": "Trend + seasonal decomposition (lightweight baseline)",
            },
        ]
    }
