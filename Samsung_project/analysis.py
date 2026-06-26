"""
analysis.py
Получение исторических данных по тикеру, расчёт технических индикаторов
и построение НАИВНОЙ (чисто иллюстративной) трендовой проекции.

ВАЖНО: simple_trend_forecast() — это линейная экстраполяция последних цен,
а НЕ предсказание будущей цены. Её единственная цель — визуально показать,
куда смотрит текущий краткосрочный трend, если он сохранится без изменений
(что на реальном рынке почти никогда не выполняется в точности).
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib

matplotlib.use("Agg")  # без графического дисплея (сервер)
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


class TickerNotFoundError(Exception):
    pass


@dataclass
class IndicatorSnapshot:
    ticker: str
    last_price: float
    change_pct_1d: float
    sma20: float
    sma50: float
    rsi14: float
    macd: float
    macd_signal: float
    volatility_30d_pct: float
    trend_5d_projection_pct: float  # наивная проекция в %, см. дисклеймер выше


def fetch_history(ticker: str, period: str = "6mo") -> pd.DataFrame:
    """Загружает исторические дневные свечи по тикеру через yfinance."""
    ticker = ticker.strip().upper()
    data = yf.Ticker(ticker)
    df = data.history(period=period, interval="1d")
    if df.empty:
        raise TickerNotFoundError(
            f"Не удалось найти данные по тикеру «{ticker}». "
            "Проверьте написание (например: AAPL, TSLA, SBER.ME, GAZP.ME)."
        )
    df = df.dropna(subset=["Close"])
    return df


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def _macd(series: pd.Series):
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    return macd_line, signal_line


def compute_indicators(df: pd.DataFrame, ticker: str) -> tuple[pd.DataFrame, IndicatorSnapshot]:
    """Считает SMA20/50, RSI14, MACD, волатильность и наивную проекцию тренда."""
    df = df.copy()
    df["SMA20"] = df["Close"].rolling(window=20, min_periods=1).mean()
    df["SMA50"] = df["Close"].rolling(window=50, min_periods=1).mean()
    df["RSI14"] = _rsi(df["Close"], 14)
    macd_line, signal_line = _macd(df["Close"])
    df["MACD"] = macd_line
    df["MACD_signal"] = signal_line

    daily_returns = df["Close"].pct_change()
    volatility_30d = daily_returns.tail(30).std() * np.sqrt(252) * 100  # годовая, %

    last_price = float(df["Close"].iloc[-1])
    prev_price = float(df["Close"].iloc[-2]) if len(df) > 1 else last_price
    change_pct_1d = (last_price / prev_price - 1) * 100 if prev_price else 0.0

    # Наивная линейная проекция на основе последних 10 точек (только для иллюстрации!)
    tail = df["Close"].tail(10).reset_index(drop=True)
    x = np.arange(len(tail))
    if len(tail) >= 2:
        slope, intercept = np.polyfit(x, tail.values, 1)
        projected = intercept + slope * (len(tail) + 4)  # точка через 5 шагов вперёд
        trend_5d_projection_pct = (projected / last_price - 1) * 100
    else:
        trend_5d_projection_pct = 0.0

    snapshot = IndicatorSnapshot(
        ticker=ticker.upper(),
        last_price=last_price,
        change_pct_1d=change_pct_1d,
        sma20=float(df["SMA20"].iloc[-1]),
        sma50=float(df["SMA50"].iloc[-1]),
        rsi14=float(df["RSI14"].iloc[-1]),
        macd=float(df["MACD"].iloc[-1]),
        macd_signal=float(df["MACD_signal"].iloc[-1]),
        volatility_30d_pct=float(volatility_30d) if not np.isnan(volatility_30d) else 0.0,
        trend_5d_projection_pct=float(trend_5d_projection_pct),
    )
    return df, snapshot


def render_chart(df: pd.DataFrame, snapshot: IndicatorSnapshot) -> io.BytesIO:
    """Рисует график цены + SMA20/50 и наивную проекцию тренда. Возвращает PNG в памяти."""
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)

    ax.plot(df.index, df["Close"], label="Цена закрытия", color="#1f77b4", linewidth=1.6)
    ax.plot(df.index, df["SMA20"], label="SMA20", color="#ff7f0e", linewidth=1.1)
    ax.plot(df.index, df["SMA50"], label="SMA50", color="#2ca02c", linewidth=1.1)

    # Наивная проекция тренда — пунктиром, в виде одной точки через 5 дней вперёд
    last_date = df.index[-1]
    future_date = last_date + pd.Timedelta(days=7)
    projected_price = snapshot.last_price * (1 + snapshot.trend_5d_projection_pct / 100)
    ax.plot(
        [last_date, future_date],
        [snapshot.last_price, projected_price],
        linestyle="--",
        color="#d62728",
        linewidth=1.3,
        label="Наивная проекция тренда (иллюстрация, не прогноз)",
    )

    ax.set_title(f"{snapshot.ticker}: цена и технические индикаторы")
    ax.set_ylabel("Цена")
    ax.legend(fontsize=8, loc="best")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    fig.autofmt_xdate()
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf
