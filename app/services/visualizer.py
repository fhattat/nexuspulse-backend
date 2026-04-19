"""NexusPulse AI - Visualization Engine

Generates Plotly chart JSON from DataFrame analysis results.
Charts are returned as Plotly JSON (not images) so the React
frontend can render them interactively with react-plotly.js.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from typing import Any

# NexusPulse brand colors
COLORS = {
    "primary": "#0f3460",
    "accent": "#e94560",
    "secondary": "#16213e",
    "success": "#00b894",
    "warning": "#fdcb6e",
    "info": "#74b9ff",
    "palette": ["#0f3460", "#e94560", "#00b894", "#fdcb6e", "#74b9ff",
                "#a29bfe", "#fd79a8", "#55a3e8", "#ffeaa7", "#81ecec"],
}

LAYOUT_DEFAULTS = dict(
    template="plotly_white",
    font=dict(family="Inter, sans-serif", size=12, color="#333"),
    margin=dict(l=50, r=30, t=50, b=50),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
)


class Visualizer:
    """Generates Plotly chart JSON from DataFrames."""

    @staticmethod
    def _to_json(fig: go.Figure) -> dict:
        """Convert a Plotly figure to JSON dict for frontend rendering."""
        import json
        return json.loads(fig.to_json())

    # ----------------------------------------------------------
    # Chart Generators
    # ----------------------------------------------------------
    def monthly_revenue_trend(self, df: pd.DataFrame) -> dict:
        """Line chart: monthly revenue over time."""
        df = df.copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df["Month"] = df["Date"].dt.to_period("M").dt.to_timestamp()

        monthly = df.groupby("Month")["Total_Revenue"].sum().reset_index()

        fig = px.line(
            monthly, x="Month", y="Total_Revenue",
            title="Monthly Revenue Trend",
            labels={"Total_Revenue": "Revenue (USD)", "Month": ""},
            color_discrete_sequence=[COLORS["primary"]],
        )
        fig.update_traces(line=dict(width=2.5), mode="lines+markers",
                          marker=dict(size=6))
        fig.update_layout(**LAYOUT_DEFAULTS)
        return self._to_json(fig)

    def revenue_by_region(self, df: pd.DataFrame) -> dict:
        """Horizontal bar chart: total revenue per region."""
        region_rev = (df.groupby("Region")["Total_Revenue"]
                      .sum().sort_values().reset_index())

        fig = px.bar(
            region_rev, x="Total_Revenue", y="Region",
            orientation="h",
            title="Revenue by Region",
            labels={"Total_Revenue": "Revenue (USD)", "Region": ""},
            color_discrete_sequence=[COLORS["primary"]],
        )
        fig.update_layout(**LAYOUT_DEFAULTS)
        return self._to_json(fig)

    def revenue_by_product(self, df: pd.DataFrame) -> dict:
        """Pie chart: revenue share by product category."""
        prod_rev = df.groupby("Product_Category")["Total_Revenue"].sum().reset_index()

        fig = px.pie(
            prod_rev, values="Total_Revenue", names="Product_Category",
            title="Revenue Share by Product Category",
            color_discrete_sequence=COLORS["palette"],
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        fig.update_layout(**LAYOUT_DEFAULTS)
        return self._to_json(fig)

    def cancellation_by_product(self, df: pd.DataFrame) -> dict:
        """Bar chart: cancellation count per product category."""
        cancelled = df[df["Status"] == "Cancelled"]
        cancel_counts = (cancelled.groupby("Product_Category")["Transaction_ID"]
                         .count().sort_values(ascending=True).reset_index())
        cancel_counts.columns = ["Product_Category", "Cancellations"]

        fig = px.bar(
            cancel_counts, x="Cancellations", y="Product_Category",
            orientation="h",
            title="Cancellations by Product Category",
            labels={"Product_Category": ""},
            color_discrete_sequence=[COLORS["accent"]],
        )
        fig.update_layout(**LAYOUT_DEFAULTS)
        return self._to_json(fig)

    def cancellation_by_region_product(self, df: pd.DataFrame) -> dict:
        """Grouped bar chart: cancellations per region × product."""
        cancelled = df[df["Status"] == "Cancelled"]
        cross = (cancelled.groupby(["Region", "Product_Category"])["Transaction_ID"]
                 .count().reset_index())
        cross.columns = ["Region", "Product_Category", "Cancellations"]

        fig = px.bar(
            cross, x="Region", y="Cancellations", color="Product_Category",
            barmode="group",
            title="Cancellations: Region × Product",
            color_discrete_sequence=COLORS["palette"],
        )
        fig.update_layout(**LAYOUT_DEFAULTS)
        return self._to_json(fig)

    def low_stock_scatter(self, df: pd.DataFrame, threshold: int = 10) -> dict:
        """Scatter plot: stock level vs quantity sold for low-stock items."""
        low = df[df["Stock_Level"] <= threshold].copy()

        fig = px.scatter(
            low, x="Stock_Level", y="Quantity",
            color="Product_Category", size="Total_Revenue",
            title=f"Low Stock Items (Stock ≤ {threshold})",
            labels={"Stock_Level": "Stock Level", "Quantity": "Units Sold"},
            color_discrete_sequence=COLORS["palette"],
        )
        fig.update_layout(**LAYOUT_DEFAULTS)
        return self._to_json(fig)

    def status_distribution(self, df: pd.DataFrame) -> dict:
        """Donut chart: order status distribution."""
        status_counts = df["Status"].value_counts().reset_index()
        status_counts.columns = ["Status", "Count"]

        color_map = {"Completed": COLORS["success"],
                     "Cancelled": COLORS["accent"],
                     "Pending": COLORS["warning"]}

        fig = px.pie(
            status_counts, values="Count", names="Status",
            title="Order Status Distribution",
            color="Status", color_discrete_map=color_map,
            hole=0.4,
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        fig.update_layout(**LAYOUT_DEFAULTS)
        return self._to_json(fig)

    def forecast_chart(self, historical: pd.DataFrame,
                       forecast_df: pd.DataFrame, title: str = "") -> dict:
        """Line chart: historical data + forecast with confidence interval."""
        fig = go.Figure()

        # Historical
        fig.add_trace(go.Scatter(
            x=historical["Month"].astype(str),
            y=historical["Revenue"],
            mode="lines+markers",
            name="Historical",
            line=dict(color=COLORS["primary"], width=2.5),
            marker=dict(size=6),
        ))

        # Forecast
        fig.add_trace(go.Scatter(
            x=forecast_df["Month"].astype(str),
            y=forecast_df["Forecast"],
            mode="lines+markers",
            name="Forecast",
            line=dict(color=COLORS["accent"], width=2.5, dash="dash"),
            marker=dict(size=8, symbol="diamond"),
        ))

        # Confidence interval
        if "Lower" in forecast_df.columns and "Upper" in forecast_df.columns:
            fig.add_trace(go.Scatter(
                x=forecast_df["Month"].astype(str),
                y=forecast_df["Upper"],
                mode="lines", name="Upper CI",
                line=dict(width=0), showlegend=False,
            ))
            fig.add_trace(go.Scatter(
                x=forecast_df["Month"].astype(str),
                y=forecast_df["Lower"],
                mode="lines", name="95% Confidence",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(233, 69, 96, 0.15)",
            ))

        fig.update_layout(
            title=title or "Revenue Forecast",
            xaxis_title="Month",
            yaxis_title="Revenue (USD)",
            **LAYOUT_DEFAULTS,
        )
        return self._to_json(fig)

    # ----------------------------------------------------------
    # Auto-select charts based on query type
    # ----------------------------------------------------------
    def generate_summary_charts(self, df: pd.DataFrame) -> list[dict]:
        """Generate standard set of charts for executive summary."""
        return [
            {"chart_type": "line", "title": "Monthly Revenue Trend",
             "plotly_json": self.monthly_revenue_trend(df)},
            {"chart_type": "bar", "title": "Revenue by Region",
             "plotly_json": self.revenue_by_region(df)},
            {"chart_type": "pie", "title": "Revenue by Product",
             "plotly_json": self.revenue_by_product(df)},
        ]

    def generate_cancellation_charts(self, df: pd.DataFrame) -> list[dict]:
        """Charts for cancellation/return analysis."""
        return [
            {"chart_type": "bar", "title": "Cancellations by Product",
             "plotly_json": self.cancellation_by_product(df)},
            {"chart_type": "grouped_bar", "title": "Cancellations by Region × Product",
             "plotly_json": self.cancellation_by_region_product(df)},
        ]

    def generate_stock_charts(self, df: pd.DataFrame) -> list[dict]:
        """Charts for stock level analysis."""
        return [
            {"chart_type": "scatter", "title": "Low Stock Items",
             "plotly_json": self.low_stock_scatter(df)},
        ]


# Singleton
visualizer = Visualizer()
