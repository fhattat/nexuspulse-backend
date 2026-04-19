"""NexusPulse AI - Query Router Endpoint

Main query processing pipeline:
  1. Receive natural language query + session_id
  2. Classify query type via QueryRouter
  3. Route to appropriate handler (Pandas Agent, RAG, Forecaster)
  4. Generate visualizations
  5. Return structured response
"""

import time
import json
import pandas as pd
from fastapi import APIRouter, HTTPException

from app.models.schemas import QueryRequest, QueryResponse, KPI, ChartData, TableData
from app.services.session_manager import session_manager
from app.services.query_router import query_router
from app.services.pandas_agent import pandas_agent
from app.services.visualizer import visualizer

router = APIRouter(prefix="/api", tags=["query"])


@router.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """Process a natural language query against uploaded data."""
    start_time = time.time()

    # Validate session
    session = session_manager.get_session(request.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found. Please upload a file first.")

    df = session_manager.get_dataframe(request.session_id)
    if df is None:
        raise HTTPException(status_code=400, detail="No DataFrame available for this session.")

    # Step 1: Classify query
    query_type = await query_router.classify(request.query)

    # Step 2: Route to handler
    if query_type == "summary":
        response = await _handle_summary(df)
    elif query_type == "specific_query":
        response = await _handle_specific_query(df, request.query)
    elif query_type == "forecast":
        response = await _handle_forecast(df, request.query)
    elif query_type == "rag_query":
        response = await _handle_rag_query(request.query)
    else:
        response = await _handle_specific_query(df, request.query)

    response.query_type = query_type
    response.processing_time = round(time.time() - start_time, 2)
    return response


# ==============================================================
# Handler: Executive Summary
# ==============================================================
async def _handle_summary(df: pd.DataFrame) -> QueryResponse:
    """Generate executive summary with KPIs and charts."""

    # Run Pandas Agent for text analysis
    result = await pandas_agent.generate_summary(df)

    # Calculate KPIs
    total_revenue = df["Total_Revenue"].sum()
    total_orders = len(df)
    avg_order = df["Total_Revenue"].mean()
    completed = len(df[df["Status"] == "Completed"])
    cancelled = len(df[df["Status"] == "Cancelled"])
    cancel_rate = (cancelled / total_orders) * 100

    kpis = [
        KPI(label="Total Revenue", value=f"${total_revenue:,.2f}",
            trend="up"),
        KPI(label="Total Orders", value=f"{total_orders:,}"),
        KPI(label="Avg. Order Value", value=f"${avg_order:,.2f}"),
        KPI(label="Cancellation Rate", value=f"{cancel_rate:.1f}%",
            trend="down" if cancel_rate > 30 else "stable"),
    ]

    # Generate charts
    charts_data = visualizer.generate_summary_charts(df)
    charts = [ChartData(**c) for c in charts_data]

    return QueryResponse(
        query_type="summary",
        text=result["text"],
        charts=charts,
        kpis=kpis,
    )


# ==============================================================
# Handler: Specific Query
# ==============================================================
async def _handle_specific_query(df: pd.DataFrame, query: str) -> QueryResponse:
    """Handle specific data queries with appropriate visualizations."""

    # Run Pandas Agent
    result = await pandas_agent.analyze(df, query)

    # Auto-detect chart type based on query keywords
    charts = []
    q_lower = query.lower()

    cancel_kw = ["iade", "iptal", "cancel", "return", "cancelled"]
    stock_kw = ["stok", "stock", "inventory", "envanter", "tedarik"]
    region_kw = ["bölge", "region", "regional"]
    product_kw = ["ürün", "product", "kategori", "category"]

    if any(kw in q_lower for kw in cancel_kw):
        charts_data = visualizer.generate_cancellation_charts(df)
        charts = [ChartData(**c) for c in charts_data]
    elif any(kw in q_lower for kw in stock_kw):
        charts_data = visualizer.generate_stock_charts(df)
        charts = [ChartData(**c) for c in charts_data]
    elif any(kw in q_lower for kw in region_kw):
        chart_json = visualizer.revenue_by_region(df)
        charts = [ChartData(chart_type="bar", title="Revenue by Region",
                            plotly_json=chart_json)]
    elif any(kw in q_lower for kw in product_kw):
        chart_json = visualizer.revenue_by_product(df)
        charts = [ChartData(chart_type="pie", title="Revenue by Product",
                            plotly_json=chart_json)]

    return QueryResponse(
        query_type="specific_query",
        text=result["text"],
        charts=charts,
    )


# ==============================================================
# Handler: Forecast
# ==============================================================
async def _handle_forecast(df: pd.DataFrame, query: str) -> QueryResponse:
    """Handle forecasting queries with multi-model comparison."""
    from app.services.forecaster import forecaster

    # Detect product filter from query
    q_lower = query.lower()
    product_filter = None
    product_map = {
        "robot vacuum": "Robot Vacuum",
        "vr headset": "VR Headset",
        "wireless earbuds": "Wireless Earbuds",
        "smart watch": "Smart Watch",
        "smart speaker": "Smart Speaker",
    }
    for key, val in product_map.items():
        if key in q_lower:
            product_filter = val
            break

    # Detect forecast horizon
    periods = 3  # default
    if any(kw in q_lower for kw in ["6 ay", "6 month", "altı ay"]):
        periods = 6
    elif any(kw in q_lower for kw in ["1 yıl", "12 month", "bir yıl", "year"]):
        periods = 12

    # Run all models
    forecast_data = forecaster.forecast_all(df, periods=periods, product_category=product_filter)

    # Build text summary
    best = forecast_data["best_model"]
    comparison = forecast_data["comparison"]
    results = forecast_data["results"]

    filter_text = f" ({product_filter})" if product_filter else " (all products)"
    text_parts = [f"📊 **Forecast: Next {periods} months{filter_text}**\n"]

    # Best model results
    best_result = results.get(best, {})
    if best_result.get("success") and best_result.get("forecast"):
        forecasts = best_result["forecast"]
        text_parts.append(f"Best model: **{best}** (lowest MAE)\n")
        for row in forecasts:
            month_str = pd.Timestamp(row["Month"]).strftime("%B %Y")
            text_parts.append(
                f"  • {month_str}: ${row['Forecast']:,.0f} "
                f"(95% CI: ${row['Lower']:,.0f} – ${row['Upper']:,.0f})"
            )

    # Model comparison
    text_parts.append("\n📈 **Model comparison (validation set):**")
    for row in comparison:
        text_parts.append(
            f"  • {row['Model']}: MAE={row['MAE']}, RMSE={row['RMSE']}, "
            f"MAPE={row['MAPE (%)']}% {row['Status']}"
        )

    # Generate charts
    charts = []
    historical = forecast_data["historical"]

    # Chart 1: Historical + best model forecast
    if best_result.get("success") and best_result.get("forecast"):
        forecast_df = pd.DataFrame(best_result["forecast"])
        forecast_df["Month"] = pd.to_datetime(forecast_df["Month"])
        chart_json = visualizer.forecast_chart(
            historical, forecast_df,
            title=f"Revenue Forecast — {best}{filter_text}"
        )
        charts.append(ChartData(
            chart_type="line",
            title=f"Forecast: {best}",
            plotly_json=chart_json,
        ))

    # Chart 2: All models comparison (if multiple succeeded)
    successful_models = {k: v for k, v in results.items() if v.get("success")}
    if len(successful_models) > 1:
        import plotly.graph_objects as go
        import plotly.io as pio

        fig = go.Figure()

        # Historical line
        fig.add_trace(go.Scatter(
            x=historical["Month"].astype(str),
            y=historical["Revenue"],
            mode="lines+markers",
            name="Historical",
            line=dict(color="#0f3460", width=2.5),
            marker=dict(size=5),
        ))

        colors = {"Prophet": "#e94560", "SARIMA": "#00b894", "Linear Trend": "#fdcb6e"}
        for model_name, model_result in successful_models.items():
            if model_result.get("forecast"):
                fdf = pd.DataFrame(model_result["forecast"])
                fdf["Month"] = pd.to_datetime(fdf["Month"])
                fig.add_trace(go.Scatter(
                    x=fdf["Month"].astype(str),
                    y=fdf["Forecast"],
                    mode="lines+markers",
                    name=model_name,
                    line=dict(color=colors.get(model_name, "#74b9ff"), width=2, dash="dash"),
                    marker=dict(size=7, symbol="diamond"),
                ))

        fig.update_layout(
            title=f"Model Comparison{filter_text}",
            xaxis_title="Month",
            yaxis_title="Revenue (USD)",
            template="plotly_white",
            font=dict(family="DM Sans, sans-serif", size=12),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
        )

        charts.append(ChartData(
            chart_type="line",
            title="All Models Comparison",
            plotly_json=json.loads(fig.to_json()),
        ))

    # KPIs
    kpis = []
    if best_result.get("metrics"):
        m = best_result["metrics"]
        kpis = [
            KPI(label="Best Model", value=best),
            KPI(label="MAE", value=f"${m['MAE']:,.0f}"),
            KPI(label="RMSE", value=f"${m['RMSE']:,.0f}"),
            KPI(label="MAPE", value=f"{m['MAPE']:.1f}%",
                trend="up" if m["MAPE"] < 15 else "down"),
        ]

    # Comparison table
    tables = [TableData(
        title="Model Performance Comparison",
        headers=["Model", "MAE", "RMSE", "MAPE (%)", "Status"],
        rows=[[str(v) for v in row.values()] for row in comparison],
    )]

    return QueryResponse(
        query_type="forecast",
        text="\n".join(text_parts),
        charts=charts,
        kpis=kpis,
        tables=tables,
    )


# ==============================================================
# Handler: RAG Query
# ==============================================================
async def _handle_rag_query(query: str) -> QueryResponse:
    """Handle document-based queries via RAG Pipeline."""
    from app.services.rag_pipeline import rag_pipeline

    if not rag_pipeline.is_initialized:
        return QueryResponse(
            query_type="rag_query",
            text="⚠️ RAG Pipeline is not initialized. No documents have been ingested yet.\n\n"
                 "To activate RAG, send a POST request to `/api/rag/ingest-defaults` to load "
                 "the default NexusPulse PDF documents, or upload PDFs via `/api/rag/ingest`.",
        )

    result = await rag_pipeline.query(query, top_k=5)

    # Build source info text
    source_text = ""
    if result["sources"]:
        source_names = [s["filename"] for s in result["sources"]]
        source_text = f"\n\n📄 Sources: {', '.join(source_names)}"

    # Build tables for source details
    tables = []
    if result["sources"]:
        tables.append(TableData(
            title="Source Documents",
            headers=["Document", "Type", "Page", "Relevance"],
            rows=[
                [s["filename"], s["doc_type"], str(s["page"] + 1),
                 f"{s['relevance_score']:.4f}"]
                for s in result["sources"]
            ],
        ))

    return QueryResponse(
        query_type="rag_query",
        text=result["answer"] + source_text,
        tables=tables,
    )
