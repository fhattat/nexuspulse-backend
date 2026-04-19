"""NexusPulse AI - Query Router Service

Classifies incoming natural language queries into one of four types:
  - summary        → Executive summary / overview request
  - specific_query → Specific data question (filtering, aggregation)
  - forecast       → Future prediction / forecasting request
  - rag_query      → Document-based question (PDF knowledge base)

Uses Groq LLM for classification with a structured prompt.
"""

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from app.core.config import settings


ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a query classifier for an e-commerce analytics platform.

Classify the user's query into EXACTLY ONE of these categories:

1. "summary" - Executive summary, overview, general performance report, dashboard overview.
   Examples: "Give me an executive summary", "Show overall performance", "Summarize the data"

2. "specific_query" - Specific data question requiring filtering, grouping, or aggregation.
   Examples: "Which product has the most returns?", "What is the revenue by region?",
   "Show me low stock items", "Average order value for Smart Watch"

3. "forecast" - Prediction or forecasting about future values.
   Examples: "Predict next month's sales", "What will revenue be in January?",
   "Sales forecast for 2026", "Estimate future demand"

4. "rag_query" - Questions about company policies, product specs, or documentation.
   Examples: "What is the return policy?", "VR Headset warranty terms",
   "What does the strategy document say about Europe?"

Respond with ONLY the category name, nothing else. No explanation, no punctuation."""),
    ("human", "{query}")
])


class QueryRouter:
    """Routes queries to the appropriate processing pipeline."""

    def __init__(self):
        self._llm = None

    @property
    def llm(self) -> ChatGroq:
        if self._llm is None:
            self._llm = ChatGroq(
                api_key=settings.GROQ_API_KEY,
                model_name=settings.GROQ_MODEL_NAME,
                temperature=0,
                max_tokens=20,
            )
        return self._llm

    async def classify(self, query: str) -> str:
        """Classify a query into one of four categories."""
        try:
            chain = ROUTER_PROMPT | self.llm
            result = await chain.ainvoke({"query": query})
            category = result.content.strip().lower().replace('"', '').replace("'", "")

            valid = {"summary", "specific_query", "forecast", "rag_query"}
            if category in valid:
                return category

            # Fallback: keyword-based classification
            return self._keyword_fallback(query)

        except Exception as e:
            print(f"[QueryRouter] LLM classification failed: {e}")
            return self._keyword_fallback(query)

    @staticmethod
    def _keyword_fallback(query: str) -> str:
        """Simple keyword-based fallback classifier."""
        q = query.lower()

        forecast_kw = ["tahmin", "forecast", "predict", "gelecek", "next month", "next year",
                       "estimation", "project", "2026", "future"]
        if any(kw in q for kw in forecast_kw):
            return "forecast"

        summary_kw = ["özet", "summary", "overview", "genel", "dashboard", "report",
                      "performans", "performance", "overall"]
        if any(kw in q for kw in summary_kw):
            return "summary"

        rag_kw = ["policy", "politika", "warranty", "garanti", "strategy", "strateji",
                  "document", "doküman", "guide", "kılavuz", "procedure", "prosedür",
                  "return policy", "iade politikası", "specification", "spec"]
        if any(kw in q for kw in rag_kw):
            return "rag_query"

        return "specific_query"


# Singleton
query_router = QueryRouter()
