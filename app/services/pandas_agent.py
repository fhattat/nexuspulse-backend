"""NexusPulse AI - Pandas Analysis Agent

Uses LangChain's Pandas Agent to convert natural language queries
into Python/Pandas operations on the uploaded DataFrame.

The agent:
  1. Receives a DataFrame + natural language query
  2. Generates and executes Pandas code via LLM
  3. Returns structured results (text + data for visualization)
"""

import json
import pandas as pd
from typing import Any

from langchain_groq import ChatGroq
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent

from app.core.config import settings


AGENT_PREFIX = """You are a senior data analyst working with an e-commerce dataset.
The DataFrame `df` contains transaction data with these columns:
{columns}

Dataset summary:
- Total rows: {row_count}
- Date range: {date_min} to {date_max}
- Product categories: {categories}
- Regions: {regions}
- Order statuses: {statuses}

IMPORTANT RULES:
1. Always use the actual DataFrame `df` for calculations - never make up numbers.
2. When asked about returns/cancellations, filter by Status == 'Cancelled'.
3. For revenue analysis, use the 'Total_Revenue' column.
4. For time-based analysis, convert 'Date' to datetime first.
5. Round all monetary values to 2 decimal places.
6. Round all percentages to 1 decimal place.
7. Return results as clear, structured text.
8. If the query is about "iade" (Turkish for return), treat it as Status == 'Cancelled'.

When generating a response, structure it as:
- A clear textual answer
- Key numbers and findings
- Any notable patterns or insights
"""


class PandasAgent:
    """Wraps LangChain Pandas Agent for natural language DataFrame querying."""

    def __init__(self):
        self._llm = None

    @property
    def llm(self) -> ChatGroq:
        if self._llm is None:
            self._llm = ChatGroq(
                api_key=settings.GROQ_API_KEY,
                model_name=settings.GROQ_MODEL_NAME,
                temperature=0,
                max_tokens=2048,
            )
        return self._llm

    async def analyze(self, df: pd.DataFrame, query: str) -> dict[str, Any]:
        """Run a natural language query against the DataFrame.

        Returns:
            {
                "text": str,          # Natural language answer
                "raw_result": Any,    # Raw agent output
                "success": bool
            }
        """
        try:
            # Prepare context
            df_copy = df.copy()
            df_copy["Date"] = pd.to_datetime(df_copy["Date"])

            prefix = AGENT_PREFIX.format(
                columns=", ".join(df_copy.columns.tolist()),
                row_count=len(df_copy),
                date_min=df_copy["Date"].min().strftime("%Y-%m-%d"),
                date_max=df_copy["Date"].max().strftime("%Y-%m-%d"),
                categories=", ".join(df_copy["Product_Category"].unique().tolist()),
                regions=", ".join(df_copy["Region"].unique().tolist()),
                statuses=", ".join(df_copy["Status"].unique().tolist()),
            )

            # Create agent
            agent = create_pandas_dataframe_agent(
                llm=self.llm,
                df=df_copy,
                agent_type="zero-shot-react-description",
                prefix=prefix,
                verbose=True,
                allow_dangerous_code=True,
                max_iterations=8,
                handle_parsing_errors=True,
            )

            # Execute
            result = await agent.ainvoke({"input": query})
            output_text = result.get("output", str(result))

            return {
                "text": output_text,
                "raw_result": output_text,
                "success": True,
            }

        except Exception as e:
            error_msg = f"Analysis error: {str(e)}"
            print(f"[PandasAgent] {error_msg}")
            return {
                "text": error_msg,
                "raw_result": None,
                "success": False,
            }

    async def generate_summary(self, df: pd.DataFrame) -> dict[str, Any]:
        """Generate an executive summary of the entire dataset."""
        summary_query = """Provide a comprehensive executive summary including:
1. Total revenue and transaction count
2. Average order value
3. Revenue breakdown by region (top to bottom)
4. Revenue breakdown by product category
5. Order status distribution (Completed vs Cancelled vs Pending)
6. Monthly revenue trend (any notable patterns?)
7. Top performing and underperforming segments

Format the response as a professional executive summary with clear sections."""

        return await self.analyze(df, summary_query)

    async def get_analysis_data(self, df: pd.DataFrame, query: str) -> dict[str, Any]:
        """Get structured data for visualization alongside text analysis."""
        data_query = f"""{query}

After answering, also provide the key data points as a Python dictionary
that could be used for visualization. Include relevant groupby results."""

        return await self.analyze(df, data_query)


# Singleton
pandas_agent = PandasAgent()
