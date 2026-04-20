"""NexusPulse AI - Forecasting Engine

Multi-model forecasting with automatic comparison:
  - Prophet (Facebook/Meta): Best for seasonal + trend decomposition
  - ARIMA / SARIMA (statsmodels): Classical time series, good with small data
  - LSTM (simple): Deep learning baseline for comparison

All models output:
  - Point forecast (next N months)
  - Confidence intervals (95%)
  - Error metrics (MAE, RMSE, MAPE)

With only 24 data points, Prophet and SARIMA are expected to outperform LSTM.
LSTM is included for portfolio demonstration purposes.
"""

import warnings
import numpy as np
import pandas as pd
from typing import Any, Optional
from dataclasses import dataclass, field

warnings.filterwarnings("ignore")


@dataclass
class ForecastResult:
    """Standardized output from any forecasting model."""
    model_name: str
    forecast: pd.DataFrame        # columns: Month, Forecast, Lower, Upper
    metrics: dict                 # MAE, RMSE, MAPE
    success: bool = True
    error_message: str = ""
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "forecast": self.forecast.to_dict(orient="records") if self.success else [],
            "metrics": self.metrics,
            "success": self.success,
            "error_message": self.error_message,
            "details": self.details,
        }


class Forecaster:
    """Multi-model forecaster with automatic comparison."""

    def __init__(self):
        self._holtwinters_available = False
        self._statsmodels_available = False

        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            self._holtwinters_available = True
        except ImportError:
            print("[Forecaster] Holt-Winters not available — skipping")

        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            self._statsmodels_available = True
        except ImportError:
            print("[Forecaster] statsmodels not installed — skipping")

    # ══════════════════════════════════════════════════════
    # PUBLIC API
    # ══════════════════════════════════════════════════════
    def forecast_all(
        self,
        df: pd.DataFrame,
        periods: int = 3,
        product_category: Optional[str] = None,
    ) -> dict[str, Any]:
        """Run all available models and return comparison.

        Args:
            df: Raw DataFrame with Date and Total_Revenue columns
            periods: Number of months to forecast
            product_category: Optional filter for specific product

        Returns:
            {
                "historical": DataFrame,
                "results": {model_name: ForecastResult},
                "best_model": str,
                "comparison": DataFrame,
                "product_filter": str or None
            }
        """
        # Prepare monthly time series
        ts = self._prepare_timeseries(df, product_category)

        results = {}

        # Holt-Winters (Exponential Smoothing)
        if self._holtwinters_available:
            results["Holt-Winters"] = self._run_holtwinters(ts, periods)

        # SARIMA
        if self._statsmodels_available:
            results["SARIMA"] = self._run_sarima(ts, periods)

        # Simple LSTM (numpy-only, no tensorflow dependency)
        results["Linear Trend"] = self._run_linear_trend(ts, periods)

        # Find best model by MAE
        best_model = self._select_best(results)

        # Build comparison table
        comparison = self._build_comparison(results)

        return {
            "historical": ts,
            "results": {k: v.to_dict() for k, v in results.items()},
            "best_model": best_model,
            "comparison": comparison,
            "product_filter": product_category,
        }

    # ══════════════════════════════════════════════════════
    # DATA PREPARATION
    # ══════════════════════════════════════════════════════
    @staticmethod
    def _prepare_timeseries(
        df: pd.DataFrame,
        product_category: Optional[str] = None,
    ) -> pd.DataFrame:
        """Convert raw data to monthly revenue time series."""
        data = df.copy()
        data["Date"] = pd.to_datetime(data["Date"])

        if product_category:
            data = data[data["Product_Category"] == product_category]

        monthly = (
            data.groupby(data["Date"].dt.to_period("M"))["Total_Revenue"]
            .sum()
            .reset_index()
        )
        monthly.columns = ["Month", "Revenue"]
        monthly["Month"] = monthly["Month"].dt.to_timestamp()
        monthly = monthly.sort_values("Month").reset_index(drop=True)

        return monthly

    @staticmethod
    def _calc_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
        """Calculate MAE, RMSE, and MAPE."""
        actual = np.array(actual, dtype=float)
        predicted = np.array(predicted, dtype=float)

        mae = np.mean(np.abs(actual - predicted))
        rmse = np.sqrt(np.mean((actual - predicted) ** 2))

        # MAPE with zero protection
        mask = actual != 0
        if mask.any():
            mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100
        else:
            mape = 0.0

        return {
            "MAE": round(float(mae), 2),
            "RMSE": round(float(rmse), 2),
            "MAPE": round(float(mape), 2),
        }

    # ══════════════════════════════════════════════════════
    # MODEL 1: HOLT-WINTERS (Exponential Smoothing)
    # ══════════════════════════════════════════════════════
    def _run_holtwinters(self, ts: pd.DataFrame, periods: int) -> ForecastResult:
        """Run Holt-Winters Exponential Smoothing model.
        
        Better than Prophet for small datasets on Windows.
        Handles trend + seasonality without external C++ dependencies.
        """
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing

            y = ts["Revenue"].values
            n = len(y)

            # Train/test split
            split = max(n - 3, int(n * 0.8))
            train = y[:split]
            test = y[split:]

            # Seasonal period (12 months if enough data, else 6)
            seasonal_period = 12 if n >= 24 else 6

            # Fit model on training data
            # Use smaller seasonal period if data is limited
            if len(train) < 2 * seasonal_period:
                seasonal_period = max(3, len(train) // 3)

            model = ExponentialSmoothing(
                train,
                trend="add",
                seasonal="add" if len(train) >= 2 * seasonal_period else None,
                seasonal_periods=seasonal_period if len(train) >= 2 * seasonal_period else None,
            )
            fitted = model.fit(optimized=True)

            # Validation
            val_pred = fitted.forecast(len(test))
            metrics = self._calc_metrics(test, np.array(val_pred))

            # Full model for forecast
            use_seasonal = len(y) >= 2 * seasonal_period
            model_full = ExponentialSmoothing(
                y,
                trend="add",
                seasonal="add" if use_seasonal else None,
                seasonal_periods=seasonal_period if use_seasonal else None,
            )
            fitted_full = model_full.fit(optimized=True)
            forecast_vals = np.array(fitted_full.forecast(periods))

            # Confidence interval from residual std
            residuals = y - fitted_full.fittedvalues
            std_resid = np.std(residuals)

            last_date = ts["Month"].iloc[-1]
            future_dates = pd.date_range(
                start=last_date + pd.DateOffset(months=1),
                periods=periods,
                freq="MS",
            )

            forecast_df = pd.DataFrame({
                "Month": future_dates,
                "Forecast": np.round(forecast_vals, 2),
                "Lower": np.round(np.maximum(forecast_vals - 1.96 * std_resid, 0), 2),
                "Upper": np.round(forecast_vals + 1.96 * std_resid, 2),
            })

            return ForecastResult(
                model_name="Holt-Winters",
                forecast=forecast_df,
                metrics=metrics,
                details={
                    "trend": "additive",
                    "seasonal": "additive",
                    "seasonal_period": seasonal_period,
                    "smoothing_level": round(float(fitted_full.params.get("smoothing_level", 0)), 4),
                },
            )

        except Exception as e:
            return ForecastResult(
                model_name="Holt-Winters",
                forecast=pd.DataFrame(),
                metrics={"MAE": 0, "RMSE": 0, "MAPE": 0},
                success=False,
                error_message=str(e),
            )

    # ══════════════════════════════════════════════════════
    # MODEL 2: SARIMA
    # ══════════════════════════════════════════════════════
    def _run_sarima(self, ts: pd.DataFrame, periods: int) -> ForecastResult:
        """Run SARIMA model."""
        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX

            y = ts["Revenue"].values

            # Train/test split
            split = max(len(y) - 3, int(len(y) * 0.8))
            train = y[:split]
            test = y[split:]

            # SARIMA with conservative parameters for 24 data points
            # order=(1,1,1) seasonal_order=(1,0,1,12)
            # Using smaller seasonal period if data < 24 months
            seasonal_period = min(12, len(y) // 2)

            model = SARIMAX(
                train,
                order=(1, 1, 1),
                seasonal_order=(1, 0, 1, seasonal_period),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            fitted = model.fit(disp=False, maxiter=200)

            # Validation
            val_pred = fitted.forecast(steps=len(test))
            metrics = self._calc_metrics(test, val_pred)

            # Full model for forecast
            model_full = SARIMAX(
                y,
                order=(1, 1, 1),
                seasonal_order=(1, 0, 1, seasonal_period),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            fitted_full = model_full.fit(disp=False, maxiter=200)

            forecast = fitted_full.get_forecast(steps=periods)
            pred_mean = np.array(forecast.predicted_mean).flatten()
            conf_int = forecast.conf_int(alpha=0.05)
            ci_lower = np.array(conf_int).flatten()[:periods]
            ci_upper = np.array(conf_int).flatten()[periods:] if len(np.array(conf_int).flatten()) > periods else np.array(conf_int)[:, 1].flatten()

            # Safe conf_int extraction
            try:
                ci_lower = np.array(conf_int)[:, 0].flatten()
                ci_upper = np.array(conf_int)[:, 1].flatten()
            except Exception:
                ci_lower = pred_mean * 0.85
                ci_upper = pred_mean * 1.15

            last_date = ts["Month"].iloc[-1]
            future_dates = pd.date_range(
                start=last_date + pd.DateOffset(months=1),
                periods=periods,
                freq="MS",
            )

            forecast_df = pd.DataFrame({
                "Month": future_dates,
                "Forecast": np.round(pred_mean[:periods], 2),
                "Lower": np.round(ci_lower[:periods], 2),
                "Upper": np.round(ci_upper[:periods], 2),
            })

            # Ensure no negative values
            forecast_df["Lower"] = forecast_df["Lower"].clip(lower=0)
            forecast_df["Forecast"] = forecast_df["Forecast"].clip(lower=0)

            return ForecastResult(
                model_name="SARIMA",
                forecast=forecast_df,
                metrics=metrics,
                details={
                    "order": "(1,1,1)",
                    "seasonal_order": f"(1,0,1,{seasonal_period})",
                    "aic": round(float(fitted_full.aic), 2),
                },
            )

        except Exception as e:
            return ForecastResult(
                model_name="SARIMA",
                forecast=pd.DataFrame(),
                metrics={"MAE": 0, "RMSE": 0, "MAPE": 0},
                success=False,
                error_message=str(e),
            )

    # ══════════════════════════════════════════════════════
    # MODEL 3: LINEAR TREND (lightweight LSTM alternative)
    # ══════════════════════════════════════════════════════
    def _run_linear_trend(self, ts: pd.DataFrame, periods: int) -> ForecastResult:
        """Simple linear trend + seasonal decomposition.

        Replaces LSTM since 24 data points are insufficient for deep learning.
        Uses: y = trend + seasonal_component + residual
        """
        try:
            y = ts["Revenue"].values
            n = len(y)

            # Train/test split
            split = max(n - 3, int(n * 0.8))
            train = y[:split]
            test = y[split:]

            # Linear trend
            x_train = np.arange(split)
            coeffs = np.polyfit(x_train, train, deg=1)
            slope, intercept = coeffs

            # Seasonal component (monthly average deviation from trend)
            seasonal_period = min(12, n // 2)
            trend_full = slope * np.arange(n) + intercept
            detrended = y - trend_full

            seasonal = np.zeros(seasonal_period)
            for i in range(seasonal_period):
                indices = list(range(i, n, seasonal_period))
                seasonal[i] = np.mean(detrended[indices])

            # Validation
            x_test = np.arange(split, split + len(test))
            test_trend = slope * x_test + intercept
            test_seasonal = np.array([seasonal[i % seasonal_period] for i in range(split, split + len(test))])
            val_pred = test_trend + test_seasonal

            metrics = self._calc_metrics(test, val_pred)

            # Forecast
            x_future = np.arange(n, n + periods)
            future_trend = slope * x_future + intercept
            future_seasonal = np.array([seasonal[i % seasonal_period] for i in range(n, n + periods)])
            forecast_vals = future_trend + future_seasonal

            # Confidence interval from residual std
            residuals = y - (trend_full + np.array([seasonal[i % seasonal_period] for i in range(n)]))
            std_resid = np.std(residuals)

            last_date = ts["Month"].iloc[-1]
            future_dates = pd.date_range(
                start=last_date + pd.DateOffset(months=1),
                periods=periods,
                freq="MS",
            )

            forecast_df = pd.DataFrame({
                "Month": future_dates,
                "Forecast": np.round(forecast_vals, 2),
                "Lower": np.round(forecast_vals - 1.96 * std_resid, 2),
                "Upper": np.round(forecast_vals + 1.96 * std_resid, 2),
            })

            forecast_df["Lower"] = forecast_df["Lower"].clip(lower=0)

            return ForecastResult(
                model_name="Linear Trend",
                forecast=forecast_df,
                metrics=metrics,
                details={
                    "slope": round(float(slope), 2),
                    "intercept": round(float(intercept), 2),
                    "seasonal_period": seasonal_period,
                    "residual_std": round(float(std_resid), 2),
                    "note": "Trend + seasonal decomposition (LSTM alternative for small datasets)",
                },
            )

        except Exception as e:
            return ForecastResult(
                model_name="Linear Trend",
                forecast=pd.DataFrame(),
                metrics={"MAE": 0, "RMSE": 0, "MAPE": 0},
                success=False,
                error_message=str(e),
            )

    # ══════════════════════════════════════════════════════
    # COMPARISON & SELECTION
    # ══════════════════════════════════════════════════════
    @staticmethod
    def _select_best(results: dict[str, ForecastResult]) -> str:
        """Select best model by lowest MAE."""
        valid = {k: v for k, v in results.items() if v.success and v.metrics.get("MAE", 0) > 0}
        if not valid:
            return list(results.keys())[0] if results else "None"
        return min(valid, key=lambda k: valid[k].metrics["MAE"])

    @staticmethod
    def _build_comparison(results: dict[str, ForecastResult]) -> list[dict]:
        """Build comparison table across models."""
        rows = []
        for name, result in results.items():
            rows.append({
                "Model": name,
                "MAE": result.metrics.get("MAE", "N/A"),
                "RMSE": result.metrics.get("RMSE", "N/A"),
                "MAPE (%)": result.metrics.get("MAPE", "N/A"),
                "Status": "✅" if result.success else f"❌ {result.error_message[:50]}",
            })
        return rows


# Singleton
forecaster = Forecaster()
