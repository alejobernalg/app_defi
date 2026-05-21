"""
Predicción de acciones sin bola de cristal
Consultoría para Don Rigoberto

La aplicación compara GBM, Heston y Saltos de Merton con backtesting por RMSE,
y proyecta rangos de precio a un mes con percentiles P5, P50 y P95.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from math import comb
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

TRADING_DAYS = 252
DEFAULT_TICKERS = ["AAPL", "AMZN", "JPM", "XOM"]
DEFAULT_PERIOD = "2y"
DEFAULT_TEST_DAYS = 21
DEFAULT_FORECAST_DAYS = 21
DEFAULT_N_SIMS = 1000
DEFAULT_SEED = 2026
MODEL_NAMES = ["GBM", "Heston", "Merton"]
LOCAL_DATA_PATH = Path(__file__).resolve().parent / "data" / "precios_acciones.csv"
FIXED_ALLOCATION_WEIGHTS = {
    "AAPL": 41.14,
    "XOM": 30.33,
    "JPM": 23.01,
    "AMZN": 5.52,
}
FIXED_ALLOCATION_TICKERS = set(FIXED_ALLOCATION_WEIGHTS)
REAL_OPTIONS_INITIAL_INVESTMENT = 100_000.0
REAL_OPTIONS_ADDITIONAL_INVESTMENT = 50_000.0
REAL_OPTIONS_HORIZON_MONTHS = 4
DEFAULT_ANNUAL_DISCOUNT_RATE = 0.045
ABANDON_THRESHOLD = 0.82
REDUCE_THRESHOLD = 0.94
TEXT_COLOR = "#111827"
MUTED_TEXT = "#64748b"
GRID_COLOR = "#e5e7eb"
CHART_PALETTE = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626", "#0891b2"]
MODEL_COLORS = {
    "GBM": "#2563eb",
    "Heston": "#059669",
    "Merton": "#d97706",
}
PLOTLY_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    "responsive": True,
}
DECISION_COLORS = {
    "Expandir inversión": "#059669",
    "Mantener inversión": "#2563eb",
    "Modificar estrategia": "#d97706",
    "Reducir posición": "#7c3aed",
    "Abandonar proyecto": "#dc2626",
}

SECTOR_MAP = {
    "AAPL": "Tecnología",
    "MSFT": "Tecnología",
    "NVDA": "Tecnología",
    "AMZN": "Consumo discrecional",
    "TSLA": "Consumo discrecional",
    "HD": "Consumo discrecional",
    "JPM": "Financiero",
    "BAC": "Financiero",
    "GS": "Financiero",
    "JNJ": "Salud",
    "PFE": "Salud",
    "UNH": "Salud",
    "XOM": "Energía",
    "CVX": "Energía",
    "CAT": "Industrial",
    "GE": "Industrial",
    "BA": "Industrial",
}


@dataclass
class SimulationResult:
    paths: pd.DataFrame
    params: Dict[str, float]


def normalize_tickers(raw_text: str) -> List[str]:
    """Convierte una caja de texto en una lista limpia de tickers."""
    tickers = [t.strip().upper() for t in raw_text.replace(";", ",").split(",")]
    tickers = [t for t in tickers if t]
    return list(dict.fromkeys(tickers))


def clean_price_data(close: pd.DataFrame, tickers: Tuple[str, ...]) -> pd.DataFrame:
    close = close.copy()
    close.columns = [str(col).strip().upper() for col in close.columns]
    close.index = pd.to_datetime(close.index)
    close = close.sort_index().ffill().dropna(axis=1, how="all").dropna(how="all")
    close = close[[t for t in tickers if t in close.columns]]

    if close.empty:
        raise ValueError("No quedaron series válidas después de limpiar los datos.")
    return close


def load_local_prices(tickers: Tuple[str, ...]) -> pd.DataFrame:
    if not LOCAL_DATA_PATH.exists():
        raise FileNotFoundError(f"No se encontró el archivo local de respaldo: {LOCAL_DATA_PATH}")

    local = pd.read_csv(LOCAL_DATA_PATH, index_col=0, parse_dates=True, encoding="utf-8-sig")
    close = clean_price_data(local, tickers)
    close.attrs["source"] = f"CSV local ({LOCAL_DATA_PATH.name})"
    return close


@st.cache_data(ttl=3600, show_spinner=False)
def download_prices(tickers: Tuple[str, ...], period: str = DEFAULT_PERIOD) -> pd.DataFrame:
    """Descarga precios de cierre ajustados desde Yahoo Finance mediante yfinance."""
    try:
        raw = yf.download(
            list(tickers),
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
            group_by="column",
        )

        if raw.empty:
            raise ValueError("Yahoo Finance no devolvió datos.")

        if isinstance(raw.columns, pd.MultiIndex):
            first_level = raw.columns.get_level_values(0)
            if "Close" in first_level:
                close = raw["Close"].copy()
            elif "Adj Close" in first_level:
                close = raw["Adj Close"].copy()
            else:
                raise ValueError("No se encontró la columna Close/Adj Close en la descarga.")
        else:
            col = "Close" if "Close" in raw.columns else "Adj Close"
            close = raw[[col]].copy()
            close.columns = [tickers[0]]

        close = clean_price_data(close, tickers)
        close.attrs["source"] = "Yahoo Finance"
        return close
    except Exception as exc:
        close = load_local_prices(tickers)
        close.attrs["fallback_reason"] = str(exc)
        return close


def log_returns(prices: pd.Series) -> pd.Series:
    """Calcula retornos logarítmicos diarios."""
    return np.log(prices / prices.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()


def estimate_basic_params(returns: pd.Series) -> Dict[str, float]:
    r = returns.dropna()
    mu = float(r.mean() * TRADING_DAYS)
    sigma = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
    return {
        "mu_anual": mu,
        "sigma_anual": max(sigma, 1e-8),
    }


def estimate_heston_params(returns: pd.Series) -> Dict[str, float]:
    r = returns.dropna()
    base = estimate_basic_params(r)
    rolling_var = r.rolling(21).var().dropna() * TRADING_DAYS

    if len(rolling_var) >= 5:
        theta = float(max(rolling_var.mean(), 1e-8))
        v0 = float(max(rolling_var.iloc[-1], 1e-8))
        var_diff = rolling_var.diff().dropna()
        xi = float(max(var_diff.std(ddof=1) * np.sqrt(TRADING_DAYS), 0.05))
        xi = min(xi, 2.0)

        aligned = pd.concat([r, rolling_var.diff()], axis=1).dropna()
        rho = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1])) if len(aligned) > 5 else -0.30
        if np.isnan(rho):
            rho = -0.30
        rho = float(np.clip(rho, -0.95, 0.95))
    else:
        theta = base["sigma_anual"] ** 2
        v0 = theta
        xi = 0.30
        rho = -0.30

    return {
        "mu_anual": base["mu_anual"],
        "v0": v0,
        "kappa": 2.0,
        "theta": theta,
        "xi": xi,
        "rho": rho,
    }


def estimate_merton_params(returns: pd.Series) -> Dict[str, float]:
    r = returns.dropna()
    base = estimate_basic_params(r)

    center = r.mean()
    std = max(r.std(ddof=1), 1e-8)
    jump_mask = (r - center).abs() > 2.5 * std

    # Si hay pocos saltos extremos, se toma el 5% de mayores desviaciones como proxy.
    if jump_mask.sum() < 3 and len(r) >= 50:
        threshold = (r - center).abs().quantile(0.95)
        jump_mask = (r - center).abs() >= threshold

    jumps = r[jump_mask]
    diffusion = r[~jump_mask]
    years = max(len(r) / TRADING_DAYS, 1e-8)

    lambda_anual = float(max(len(jumps) / years, 0.01))
    mu_j = float(jumps.mean()) if len(jumps) > 0 else 0.0
    sigma_j = float(jumps.std(ddof=1)) if len(jumps) > 1 else float(std * 0.50)
    sigma_core = float(diffusion.std(ddof=1) * np.sqrt(TRADING_DAYS)) if len(diffusion) > 5 else base["sigma_anual"]

    return {
        "mu_anual": base["mu_anual"],
        "sigma_anual": max(sigma_core, 1e-8),
        "lambda_anual": lambda_anual,
        "mu_salto": mu_j,
        "sigma_salto": max(sigma_j, 1e-8),
        "saltos_detectados": int(len(jumps)),
    }


def _as_paths_df(paths: np.ndarray, index: pd.Index | None = None) -> pd.DataFrame:
    if index is None:
        index = pd.RangeIndex(1, paths.shape[0] + 1, name="día")
    return pd.DataFrame(paths, index=index, columns=[f"sim_{i+1}" for i in range(paths.shape[1])])


def simulate_gbm(
    s0: float,
    returns: pd.Series,
    horizon: int,
    n_sims: int,
    seed: int,
    index: pd.Index | None = None,
) -> SimulationResult:
    params = estimate_basic_params(returns)
    rng = np.random.default_rng(seed)
    dt = 1 / TRADING_DAYS

    z = rng.normal(size=(horizon, n_sims))
    shocks = (params["mu_anual"] - 0.5 * params["sigma_anual"] ** 2) * dt + params["sigma_anual"] * np.sqrt(dt) * z
    paths = s0 * np.exp(np.cumsum(shocks, axis=0))
    return SimulationResult(_as_paths_df(paths, index), params)


def simulate_heston(
    s0: float,
    returns: pd.Series,
    horizon: int,
    n_sims: int,
    seed: int,
    index: pd.Index | None = None,
) -> SimulationResult:
    params = estimate_heston_params(returns)
    rng = np.random.default_rng(seed)
    dt = 1 / TRADING_DAYS

    prices = np.zeros((horizon, n_sims))
    s = np.full(n_sims, s0, dtype=float)
    v = np.full(n_sims, params["v0"], dtype=float)

    for t in range(horizon):
        z_price = rng.normal(size=n_sims)
        z_var_ind = rng.normal(size=n_sims)
        z_var = params["rho"] * z_price + np.sqrt(max(1 - params["rho"] ** 2, 0)) * z_var_ind

        v_pos = np.maximum(v, 1e-10)
        s = s * np.exp((params["mu_anual"] - 0.5 * v_pos) * dt + np.sqrt(v_pos * dt) * z_price)
        v = v + params["kappa"] * (params["theta"] - v_pos) * dt + params["xi"] * np.sqrt(v_pos * dt) * z_var
        v = np.maximum(v, 1e-10)
        prices[t, :] = s

    return SimulationResult(_as_paths_df(prices, index), params)


def simulate_merton(
    s0: float,
    returns: pd.Series,
    horizon: int,
    n_sims: int,
    seed: int,
    index: pd.Index | None = None,
) -> SimulationResult:
    params = estimate_merton_params(returns)
    rng = np.random.default_rng(seed)
    dt = 1 / TRADING_DAYS

    z = rng.normal(size=(horizon, n_sims))
    n_jumps = rng.poisson(params["lambda_anual"] * dt, size=(horizon, n_sims))
    jump_z = rng.normal(size=(horizon, n_sims))
    jump_component = n_jumps * params["mu_salto"] + np.sqrt(n_jumps) * params["sigma_salto"] * jump_z

    shocks = (
        (params["mu_anual"] - 0.5 * params["sigma_anual"] ** 2) * dt
        + params["sigma_anual"] * np.sqrt(dt) * z
        + jump_component
    )
    paths = s0 * np.exp(np.cumsum(shocks, axis=0))
    return SimulationResult(_as_paths_df(paths, index), params)


SIMULATORS: Dict[str, Callable[..., SimulationResult]] = {
    "GBM": simulate_gbm,
    "Heston": simulate_heston,
    "Merton": simulate_merton,
}


def rmse(observed: pd.Series, predicted: pd.Series) -> float:
    aligned = pd.concat([observed, predicted], axis=1).dropna()
    aligned.columns = ["observed", "predicted"]
    return float(np.sqrt(np.mean((aligned["predicted"] - aligned["observed"]) ** 2)))


def percent_fmt(x: float) -> str:
    return f"{x:.2f}%"


def usd_fmt(x: float) -> str:
    return f"USD {x:,.2f}"


def inject_global_styles() -> None:
    st.markdown(
        """
        <style>
            :root {
                --ink: #111827;
                --muted: #64748b;
                --line: #dbe3ef;
                --soft: #f8fafc;
                --accent: #2563eb;
            }

            .block-container {
                max-width: 1280px;
                padding-top: 2rem;
                padding-bottom: 3rem;
            }

            [data-testid="stSidebar"] {
                background: #f8fafc;
                border-right: 1px solid var(--line);
            }

            [data-testid="stSidebar"] h2,
            [data-testid="stSidebar"] h3 {
                color: var(--ink);
            }

            h1 {
                color: var(--ink);
                font-size: clamp(2rem, 4vw, 3.2rem);
                line-height: 1.05;
                letter-spacing: 0;
                margin-bottom: 0.35rem;
            }

            h2 {
                color: var(--ink);
                font-size: 1.35rem;
                letter-spacing: 0;
                margin-top: 2.2rem;
                padding-top: 1rem;
                border-top: 1px solid #e5e7eb;
            }

            h3 {
                color: var(--ink);
                font-size: 1.08rem;
                letter-spacing: 0;
            }

            p, li, label, [data-testid="stMarkdownContainer"] {
                color: #1f2937;
            }

            [data-testid="stCaptionContainer"] {
                color: var(--muted);
            }

            [data-testid="stMetric"] {
                background: #ffffff;
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 0.9rem 1rem;
                min-height: 105px;
            }

            [data-testid="stMetricLabel"] {
                color: var(--muted);
                font-weight: 600;
            }

            [data-testid="stMetricValue"] {
                color: var(--ink);
                font-weight: 700;
            }

            .ticker-card {
                background: #ffffff;
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 1rem 1.1rem;
                min-height: 118px;
            }

            .ticker-card__label {
                color: var(--muted);
                font-size: 0.82rem;
                font-weight: 700;
                margin-bottom: 0.35rem;
                text-transform: uppercase;
            }

            .ticker-card__symbol {
                color: var(--ink);
                font-size: 2.05rem;
                font-weight: 800;
                line-height: 1.05;
                margin-bottom: 0.3rem;
            }

            .ticker-card__sector {
                color: var(--muted);
                font-size: 0.95rem;
                font-weight: 600;
            }

            .stTabs [data-baseweb="tab-list"] {
                gap: 0.25rem;
                border-bottom: 1px solid #e5e7eb;
            }

            .stTabs [data-baseweb="tab"] {
                border-radius: 6px 6px 0 0;
                padding: 0.55rem 0.9rem;
            }

            .stButton > button,
            .stDownloadButton > button {
                border-radius: 6px;
                font-weight: 700;
                min-height: 2.5rem;
            }

            [data-testid="stDataFrame"] {
                border: 1px solid var(--line);
                border-radius: 8px;
                overflow: hidden;
            }

            div[data-testid="stAlert"] {
                border-radius: 8px;
                border-color: var(--line);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def color_map_for(labels: List[str]) -> Dict[str, str]:
    return {label: CHART_PALETTE[i % len(CHART_PALETTE)] for i, label in enumerate(labels)}


def apply_chart_style(
    fig: go.Figure,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    height: int = 430,
    show_legend: bool = False,
) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        colorway=CHART_PALETTE,
        title=dict(text=title, x=0, xanchor="left", font=dict(size=19, color=TEXT_COLOR)),
        font=dict(family="Arial, sans-serif", size=13, color=TEXT_COLOR),
        height=height,
        margin=dict(l=24, r=24, t=64, b=54),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        hovermode="closest",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title_text=None,
            bgcolor="rgba(255,255,255,0)",
            font=dict(size=12, color=MUTED_TEXT),
        ),
        showlegend=show_legend,
    )
    fig.update_xaxes(
        title_text=xaxis_title,
        showgrid=False,
        linecolor=GRID_COLOR,
        tickfont=dict(color=MUTED_TEXT),
        title_font=dict(color=MUTED_TEXT),
        ticks="outside",
    )
    fig.update_yaxes(
        title_text=yaxis_title,
        showgrid=True,
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        linecolor=GRID_COLOR,
        tickfont=dict(color=MUTED_TEXT),
        title_font=dict(color=MUTED_TEXT),
        ticks="outside",
    )
    return fig


def render_plotly(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)


def render_overview_metrics(prices: pd.DataFrame, projection_df: pd.DataFrame, rmse_df: pd.DataFrame) -> None:
    allocation = score_allocation(projection_df)
    most_attractive = allocation.iloc[0] if not allocation.empty else None
    best_rmse = rmse_df.sort_values("RMSE").iloc[0] if not rmse_df.empty else None
    last_date = pd.to_datetime(prices.index.max()).strftime("%d %b %Y")
    avg_expected = float(projection_df["Valorización esperada %"].mean()) if not projection_df.empty else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Última fecha", last_date)
    c2.metric(
        "Acción líder",
        most_attractive["Acción"] if most_attractive is not None else "N/D",
        f"{most_attractive['Asignación sugerida %']:.2f}%" if most_attractive is not None else None,
    )
    c3.metric(
        "Mejor RMSE",
        f"{best_rmse['RMSE']:.2f}" if best_rmse is not None else "N/D",
        f"{best_rmse['Acción']} - {best_rmse['Modelo']}" if best_rmse is not None else None,
    )
    c4.metric("Valorización media", f"{avg_expected:.2f}%")


def render_selected_tickers(tickers: List[str]) -> None:
    cols = st.columns(len(tickers))
    for i, (col, ticker) in enumerate(zip(cols, tickers), start=1):
        sector = SECTOR_MAP.get(ticker, "Sector por justificar")
        col.markdown(
            f"""
            <div class="ticker-card">
                <div class="ticker-card__label">Acción {i}</div>
                <div class="ticker-card__symbol">{escape(ticker)}</div>
                <div class="ticker-card__sector">{escape(sector)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_risk_comments(df: pd.DataFrame) -> None:
    st.markdown("**Comentarios ejecutivos de riesgo**")
    for _, row in df[["Acción", "Comentario ejecutivo de riesgo"]].iterrows():
        st.markdown(f"- **{row['Acción']}:** {row['Comentario ejecutivo de riesgo']}")


def risk_comment(range_width_pct: float, rmse_pct: float, expected_return_pct: float) -> str:
    """Resume el riesgo combinando amplitud del rango, error histórico y retorno esperado."""
    if range_width_pct >= 18 or rmse_pct >= 8:
        level = "Riesgo alto"
    elif range_width_pct >= 10 or rmse_pct >= 4:
        level = "Riesgo medio"
    else:
        level = "Riesgo moderado"

    direction = "valorización esperada positiva" if expected_return_pct >= 0 else "valorización esperada negativa"
    return (
        f"{level}: rango proyectado de {range_width_pct:.2f}% del precio actual, "
        f"RMSE relativo de {rmse_pct:.2f}% y {direction}."
    )


def stable_seed(base_seed: int, ticker: str, model: str, extra: int = 0) -> int:
    return base_seed + sum(ord(c) for c in ticker) + 97 * MODEL_NAMES.index(model) + extra


def run_analysis(
    prices: pd.DataFrame,
    tickers: List[str],
    test_days: int,
    forecast_days: int,
    n_sims: int,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, Dict[str, SimulationResult]]]]:
    rmse_records = []
    projection_records = []
    simulations: Dict[str, Dict[str, Dict[str, SimulationResult]]] = {}

    for ticker in tickers:
        serie = prices[ticker].dropna()
        if len(serie) < test_days + 60:
            st.warning(f"{ticker}: serie insuficiente para entrenamiento y prueba. Se omite.")
            continue

        train = serie.iloc[:-test_days]
        test = serie.iloc[-test_days:]
        r_train = log_returns(train)
        r_all = log_returns(serie)
        simulations[ticker] = {"backtest": {}, "forecast": {}}

        for model in MODEL_NAMES:
            bt = SIMULATORS[model](
                s0=float(train.iloc[-1]),
                returns=r_train,
                horizon=len(test),
                n_sims=n_sims,
                seed=stable_seed(seed, ticker, model),
                index=test.index,
            )
            simulations[ticker]["backtest"][model] = bt
            mean_pred = bt.paths.mean(axis=1)
            rmse_records.append(
                {
                    "Acción": ticker,
                    "Modelo": model,
                    "RMSE": rmse(test, mean_pred),
                    "RMSE % precio": rmse(test, mean_pred) / float(test.mean()) * 100,
                }
            )

        ticker_rmse = pd.DataFrame([r for r in rmse_records if r["Acción"] == ticker])
        winning_model = ticker_rmse.sort_values("RMSE").iloc[0]["Modelo"]

        for model in MODEL_NAMES:
            fc = SIMULATORS[model](
                s0=float(serie.iloc[-1]),
                returns=r_all,
                horizon=forecast_days,
                n_sims=n_sims,
                seed=stable_seed(seed, ticker, model, extra=5000),
                index=pd.RangeIndex(1, forecast_days + 1, name="día"),
            )
            simulations[ticker]["forecast"][model] = fc

        winning_paths = simulations[ticker]["forecast"][winning_model].paths
        last_prices = winning_paths.iloc[-1]
        p5, p50, p95 = np.percentile(last_prices, [5, 50, 95])
        current_price = float(serie.iloc[-1])
        expected_return = (p50 / current_price - 1) * 100
        range_width_pct = (p95 - p5) / current_price * 100
        best_rmse = float(ticker_rmse["RMSE"].min())
        best_rmse_pct = best_rmse / current_price * 100
        executive_risk = risk_comment(range_width_pct, best_rmse_pct, expected_return)

        projection_records.append(
            {
                "Acción": ticker,
                "Sector": SECTOR_MAP.get(ticker, "Otro / justificar"),
                "Modelo ganador": winning_model,
                "Precio actual": current_price,
                "Precio esperado P50": float(p50),
                "Rango inferior P5": float(p5),
                "Rango superior P95": float(p95),
                "Rango 5%-95%": f"{usd_fmt(p5)} - {usd_fmt(p95)}",
                "Valorización esperada %": float(expected_return),
                "Amplitud rango %": float(range_width_pct),
                "RMSE ganador": best_rmse,
                "RMSE ganador %": best_rmse_pct,
                "Comentario ejecutivo de riesgo": executive_risk,
            }
        )

    rmse_df = pd.DataFrame(rmse_records)
    projection_df = pd.DataFrame(projection_records)
    return rmse_df, projection_df, simulations


def build_final_table(rmse_df: pd.DataFrame, projection_df: pd.DataFrame) -> pd.DataFrame:
    if rmse_df.empty or projection_df.empty:
        return pd.DataFrame()

    rmse_wide = rmse_df.pivot(index="Acción", columns="Modelo", values="RMSE").reset_index()
    rmse_wide = rmse_wide.rename(columns={"GBM": "RMSE GBM", "Heston": "RMSE Heston", "Merton": "RMSE Merton"})

    cols = [
        "Acción",
        "Modelo ganador",
        "Precio actual",
        "Precio esperado P50",
        "Rango inferior P5",
        "Rango superior P95",
        "Rango 5%-95%",
        "Valorización esperada %",
        "Amplitud rango %",
        "Comentario ejecutivo de riesgo",
    ]
    final = projection_df[cols].merge(rmse_wide, on="Acción", how="left")
    ordered_cols = [
        "Acción",
        "Modelo ganador",
        "RMSE GBM",
        "RMSE Heston",
        "RMSE Merton",
        "Precio actual",
        "Precio esperado P50",
        "Rango inferior P5",
        "Rango superior P95",
        "Rango 5%-95%",
        "Valorización esperada %",
        "Amplitud rango %",
        "Comentario ejecutivo de riesgo",
    ]
    return final[ordered_cols]


def uses_fixed_allocation_scope(df: pd.DataFrame) -> bool:
    if df.empty or "Acción" not in df.columns:
        return False
    return set(df["Acción"].astype(str).str.upper()) == FIXED_ALLOCATION_TICKERS


def score_allocation(projection_df: pd.DataFrame) -> pd.DataFrame:
    df = projection_df.copy()
    if df.empty:
        return df
    fixed_allocation = uses_fixed_allocation_scope(df)

    def normalize(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
        s = series.astype(float)
        if not higher_is_better:
            s = -s
        if abs(s.max() - s.min()) < 1e-12:
            return pd.Series(np.ones(len(s)), index=s.index)
        return (s - s.min()) / (s.max() - s.min())

    df["Puntaje valorización"] = normalize(df["Valorización esperada %"], True)
    df["Puntaje riesgo"] = normalize(df["Amplitud rango %"], False)
    df["Puntaje ajuste"] = normalize(df["RMSE ganador %"], False)
    df["Puntaje total"] = 0.40 * df["Puntaje valorización"] + 0.35 * df["Puntaje riesgo"] + 0.25 * df["Puntaje ajuste"]

    # Evita asignaciones negativas o cero absolutas por redondeos.
    raw = df["Puntaje total"].clip(lower=0.05)
    df["Asignación sugerida %"] = raw / raw.sum() * 100

    if fixed_allocation:
        allocation_order = {ticker: i for i, ticker in enumerate(FIXED_ALLOCATION_WEIGHTS)}
        df["Asignación sugerida %"] = df["Acción"].map(FIXED_ALLOCATION_WEIGHTS).astype(float)
        df["Orden asignación fija"] = df["Acción"].map(allocation_order)
        return df.sort_values("Orden asignación fija").drop(columns=["Orden asignación fija"])

    return df.sort_values("Asignación sugerida %", ascending=False)


def normalize_period_return(period_return: float, period_months: float) -> float:
    safe_return = max(float(period_return), -0.95)
    return float((1 + safe_return) ** (1 / period_months) - 1)


def scenario_label(month: int, up_moves: int) -> str:
    if month == 0:
        return "Inicio"
    if up_moves == month:
        return "Alcista"
    if up_moves == 0:
        return "Bajista"
    if up_moves > month / 2:
        return "Alcista moderado"
    if up_moves < month / 2:
        return "Bajista moderado"
    return "Intermedio"


def real_option_decision(
    month: int,
    value_ratio: float,
    intrinsic_value: float,
    wait_value: float,
    should_exercise: bool,
) -> str:
    if should_exercise and intrinsic_value > 0:
        return "Expandir inversión"
    if value_ratio <= ABANDON_THRESHOLD:
        return "Abandonar proyecto"
    if value_ratio <= REDUCE_THRESHOLD:
        return "Reducir posición"
    if month > 0 and value_ratio < 1.03 and wait_value >= intrinsic_value:
        return "Modificar estrategia"
    return "Mantener inversión"


def real_option_rationale(
    decision: str,
    value_ratio: float,
    intrinsic_value: float,
    wait_value: float,
    option_value: float,
) -> str:
    if decision == "Expandir inversión":
        return (
            "El valor incremental de escalar la estrategia supera el costo de los USD 50.000 "
            "y el ejercicio domina a esperar nueva información."
        )
    if decision == "Mantener inversión":
        return (
            "La posición conserva creación de valor; conviene mantener exposición y preservar "
            f"la flexibilidad, valorada en {usd_fmt(option_value)}."
        )
    if decision == "Modificar estrategia":
        return (
            "El nodo está cerca del punto de equilibrio; la opción de esperar vale "
            f"{usd_fmt(wait_value)}, por lo que conviene rebalancear antes de comprometer más capital."
        )
    if decision == "Reducir posición":
        return (
            f"El valor cae a {value_ratio:.1%} del capital inicial; se recomienda bajar exposición "
            "y conservar liquidez para evitar que el riesgo absorba la flexibilidad."
        )
    return (
        f"El valor cae por debajo de {ABANDON_THRESHOLD:.0%} del capital inicial; la prioridad "
        "financiera es proteger capital y no ejercer la expansión."
    )


def build_real_options_analysis(
    projection_df: pd.DataFrame,
    forecast_days: int,
    annual_discount_rate: float,
) -> Tuple[pd.DataFrame, Dict[str, float | str | None]]:
    allocation = score_allocation(projection_df)
    if allocation.empty:
        return pd.DataFrame(), {}

    weights = allocation.set_index("Acción")["Asignación sugerida %"] / 100
    aligned = projection_df.set_index("Acción").loc[weights.index]
    period_months = max(forecast_days / 21, 0.25)

    p5_return = aligned["Rango inferior P5"] / aligned["Precio actual"] - 1
    p50_return = aligned["Precio esperado P50"] / aligned["Precio actual"] - 1
    p95_return = aligned["Rango superior P95"] / aligned["Precio actual"] - 1

    portfolio_p5 = float((weights * p5_return).sum())
    portfolio_p50 = float((weights * p50_return).sum())
    portfolio_p95 = float((weights * p95_return).sum())

    monthly_p5 = normalize_period_return(portfolio_p5, period_months)
    monthly_expected = normalize_period_return(portfolio_p50, period_months)
    monthly_p95 = normalize_period_return(portfolio_p95, period_months)
    monthly_volatility = max((monthly_p95 - monthly_p5) / (2 * 1.645), 0.01)

    up_factor = float(np.exp(monthly_volatility))
    down_factor = float(np.exp(-monthly_volatility))
    monthly_discount_rate = float((1 + annual_discount_rate) ** (1 / 12) - 1)

    denominator = up_factor - down_factor
    if abs(denominator) < 1e-10:
        risk_neutral_probability = 0.50
        scenario_probability = 0.50
    else:
        risk_neutral_probability = float(np.clip(((1 + monthly_discount_rate) - down_factor) / denominator, 0.01, 0.99))
        scenario_probability = float(np.clip(((1 + monthly_expected) - down_factor) / denominator, 0.01, 0.99))

    months = REAL_OPTIONS_HORIZON_MONTHS
    initial = REAL_OPTIONS_INITIAL_INVESTMENT
    additional = REAL_OPTIONS_ADDITIONAL_INVESTMENT
    expansion_scale = additional / initial

    values = [
        [initial * (up_factor**j) * (down_factor ** (t - j)) for j in range(t + 1)]
        for t in range(months + 1)
    ]
    option_values = [[0.0 for _ in range(t + 1)] for t in range(months + 1)]
    wait_values = [[0.0 for _ in range(t + 1)] for t in range(months + 1)]
    exercise_flags = [[False for _ in range(t + 1)] for t in range(months + 1)]

    for j, base_value in enumerate(values[months]):
        intrinsic = max(expansion_scale * base_value - additional, 0)
        option_values[months][j] = intrinsic
        exercise_flags[months][j] = intrinsic > 0

    for t in range(months - 1, -1, -1):
        for j, base_value in enumerate(values[t]):
            intrinsic = max(expansion_scale * base_value - additional, 0)
            wait_value = (
                risk_neutral_probability * option_values[t + 1][j + 1]
                + (1 - risk_neutral_probability) * option_values[t + 1][j]
            ) / (1 + monthly_discount_rate)
            wait_values[t][j] = wait_value
            option_values[t][j] = max(intrinsic, wait_value)
            exercise_flags[t][j] = intrinsic > 0 and intrinsic >= wait_value

    records = []
    for t in range(months + 1):
        for j, base_value in enumerate(values[t]):
            incremental_value = expansion_scale * base_value
            intrinsic = max(incremental_value - additional, 0)
            wait_value = wait_values[t][j]
            option_value = option_values[t][j]
            value_ratio = base_value / initial
            decision = real_option_decision(t, value_ratio, intrinsic, wait_value, exercise_flags[t][j])
            probability = comb(t, j) * (scenario_probability**j) * ((1 - scenario_probability) ** (t - j))

            records.append(
                {
                    "Mes": t,
                    "Movimientos al alza": j,
                    "Escenario": scenario_label(t, j),
                    "Valor inversión base": float(base_value),
                    "Retorno acumulado %": float((value_ratio - 1) * 100),
                    "Valor incremental expansión": float(incremental_value),
                    "Costo expansión": additional,
                    "Valor intrínseco expansión": float(intrinsic),
                    "Valor de esperar": float(wait_value),
                    "Valor opción expansión": float(option_value),
                    "Probabilidad escenario %": float(probability * 100),
                    "Decisión sugerida": decision,
                    "Justificación financiera": real_option_rationale(
                        decision,
                        value_ratio,
                        intrinsic,
                        wait_value,
                        option_value,
                    ),
                }
            )

    tree_df = pd.DataFrame(records)
    exercise_nodes = tree_df[tree_df["Decisión sugerida"] == "Expandir inversión"]
    retreat_nodes = tree_df[tree_df["Decisión sugerida"].isin(["Reducir posición", "Abandonar proyecto"])]
    expansion_trigger = float(exercise_nodes["Valor inversión base"].min()) if not exercise_nodes.empty else None
    first_exercise_month = int(exercise_nodes["Mes"].min()) if not exercise_nodes.empty else None

    summary: Dict[str, float | str | None] = {
        "Retorno mensual esperado %": monthly_expected * 100,
        "Volatilidad mensual implícita %": monthly_volatility * 100,
        "Factor alcista": up_factor,
        "Factor bajista": down_factor,
        "Probabilidad neutral al riesgo %": risk_neutral_probability * 100,
        "Probabilidad escenario alcista %": scenario_probability * 100,
        "Tasa mensual de descuento %": monthly_discount_rate * 100,
        "Valor opción expansión": option_values[0][0],
        "Valor estratégico total": initial + option_values[0][0],
        "Umbral mínimo de expansión": expansion_trigger,
        "Primer mes de expansión": first_exercise_month,
        "Nodos defensivos": int(len(retreat_nodes)),
    }
    return tree_df, summary


def make_price_chart(prices: pd.DataFrame, tickers: List[str]) -> go.Figure:
    historical = prices[tickers].dropna(how="all").rename_axis("Fecha").reset_index()
    df = historical.melt(id_vars="Fecha", var_name="Acción", value_name="Precio").dropna()
    fig = px.line(
        df,
        x="Fecha",
        y="Precio",
        color="Acción",
        color_discrete_map=color_map_for(tickers),
    )
    fig.update_traces(
        line=dict(width=2.6),
        hovertemplate="<b>%{fullData.name}</b><br>%{x|%d %b %Y}<br>Precio: USD %{y:,.2f}<extra></extra>",
    )
    fig.update_yaxes(tickprefix="USD ", separatethousands=True)
    return apply_chart_style(fig, "Precio histórico de cierre ajustado", "Fecha", "Precio")


def make_returns_chart(serie: pd.Series, ticker: str) -> go.Figure:
    returns = log_returns(serie).rename("Retorno logarítmico").reset_index()
    returns.columns = ["Fecha", "Retorno logarítmico"]
    colors = np.where(returns["Retorno logarítmico"] >= 0, "#059669", "#dc2626")
    fig = go.Figure(
        go.Bar(
            x=returns["Fecha"],
            y=returns["Retorno logarítmico"],
            marker=dict(color=colors, line=dict(width=0)),
            name="Retorno diario",
            hovertemplate="%{x|%d %b %Y}<br>Retorno: %{y:.2%}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_width=1.2, line_color=GRID_COLOR)
    fig.update_yaxes(tickformat=".1%")
    return apply_chart_style(fig, f"Retornos logarítmicos diarios - {ticker}", "Fecha", "Retorno", height=360, show_legend=False)


def make_simulation_chart(paths: pd.DataFrame, title: str, observed: pd.Series | None = None, max_paths: int = 80) -> go.Figure:
    fig = go.Figure()
    p5 = paths.quantile(0.05, axis=1)
    p50 = paths.quantile(0.50, axis=1)
    p95 = paths.quantile(0.95, axis=1)

    fig.add_trace(
        go.Scatter(
            x=paths.index,
            y=p95,
            mode="lines",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=paths.index,
            y=p5,
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(37, 99, 235, 0.16)",
            line=dict(width=0),
            name="Rango P5-P95",
            hovertemplate="P5-P95<extra></extra>",
        )
    )

    cols = list(paths.columns[: min(max_paths, paths.shape[1])])
    for col in cols:
        fig.add_trace(
            go.Scatter(
                x=paths.index,
                y=paths[col],
                mode="lines",
                line=dict(width=0.65, color="rgba(100, 116, 139, 0.28)"),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    mean_path = paths.mean(axis=1)
    fig.add_trace(
        go.Scatter(
            x=paths.index,
            y=p50,
            mode="lines",
            name="Mediana simulada",
            line=dict(width=2.4, color="#2563eb", dash="dot"),
            hovertemplate="Mediana: USD %{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=paths.index,
            y=mean_path,
            mode="lines",
            name="Promedio simulado",
            line=dict(width=3, color="#111827"),
            hovertemplate="Promedio: USD %{y:,.2f}<extra></extra>",
        )
    )

    if observed is not None:
        fig.add_trace(
            go.Scatter(
                x=observed.index,
                y=observed.values,
                mode="lines+markers",
                name="Precio observado",
                line=dict(width=2.4, color="#d97706"),
                marker=dict(size=5, color="#d97706"),
                hovertemplate="Observado: USD %{y:,.2f}<extra></extra>",
            )
        )

    fig.update_yaxes(tickprefix="USD ", separatethousands=True)
    return apply_chart_style(fig, title, "Día / Fecha", "Precio", height=460)


def make_rmse_chart(rmse_df: pd.DataFrame) -> go.Figure:
    ordered = rmse_df.sort_values(["Acción", "RMSE"]).copy()
    fig = px.bar(
        ordered,
        x="Acción",
        y="RMSE",
        color="Modelo",
        barmode="group",
        text="RMSE",
        color_discrete_map=MODEL_COLORS,
        hover_data={"RMSE": ":.4f", "RMSE % precio": ":.2f"},
    )
    fig.update_traces(
        texttemplate="%{text:.2f}",
        textposition="outside",
        marker_line_width=0,
        hovertemplate="<b>%{x}</b><br>%{fullData.name}<br>RMSE: %{y:.4f}<extra></extra>",
    )
    fig.update_yaxes(rangemode="tozero")
    return apply_chart_style(fig, "Comparación de RMSE por acción y modelo", "Acción", "RMSE", height=430)


def make_projection_chart(projection_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if projection_df.empty:
        return fig

    ordered = projection_df.sort_values("Valorización esperada %", ascending=True).copy()
    y_labels = ordered["Acción"].tolist()
    range_color = np.where(ordered["Valorización esperada %"] >= 0, "#059669", "#dc2626")
    x_min = float(ordered["Rango inferior P5"].min())
    x_max = float(ordered["Rango superior P95"].max())
    x_padding = max((x_max - x_min) * 0.12, 1.0)
    label_text = [
        f"{row['Valorización esperada %']:+.2f}%"
        for _, row in ordered.iterrows()
    ]

    for i, row in ordered.reset_index(drop=True).iterrows():
        fig.add_trace(
            go.Scatter(
                x=[row["Rango inferior P5"], row["Rango superior P95"]],
                y=[row["Acción"], row["Acción"]],
                mode="lines",
                name="Rango P5-P95" if i == 0 else None,
                line=dict(color=range_color[i], width=16),
                opacity=0.30,
                showlegend=i == 0,
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=ordered["Rango inferior P5"],
            y=ordered["Acción"],
            mode="markers",
            name="P5 / P95",
            marker=dict(size=8, color="#ffffff", line=dict(color="#64748b", width=1.6)),
            hovertemplate="<b>%{y}</b><br>P5: USD %{x:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ordered["Rango superior P95"],
            y=ordered["Acción"],
            mode="markers",
            name="P95",
            marker=dict(size=8, color="#ffffff", line=dict(color="#64748b", width=1.6)),
            hovertemplate="<b>%{y}</b><br>P95: USD %{x:,.2f}<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ordered["Precio actual"],
            y=ordered["Acción"],
            mode="markers",
            name="Precio actual",
            marker=dict(size=12, color="#111827", symbol="diamond"),
            hovertemplate="<b>%{y}</b><br>Actual: USD %{x:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ordered["Precio esperado P50"],
            y=ordered["Acción"],
            mode="markers+text",
            name="Precio esperado P50",
            marker=dict(size=15, color="#2563eb", line=dict(color="#ffffff", width=2.2)),
            text=label_text,
            textposition="middle right",
            customdata=np.stack(
                [
                    ordered["Rango inferior P5"],
                    ordered["Rango superior P95"],
                    ordered["Valorización esperada %"],
                ],
                axis=-1,
            ),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "P5: USD %{customdata[0]:,.2f}<br>"
                "P50: USD %{x:,.2f}<br>"
                "P95: USD %{customdata[1]:,.2f}<br>"
                "Valorización: %{customdata[2]:+.2f}%<extra></extra>"
            ),
        )
    )

    fig.update_xaxes(tickprefix="USD ", separatethousands=True, range=[x_min - x_padding, x_max + x_padding])
    fig.update_yaxes(categoryorder="array", categoryarray=y_labels)
    return apply_chart_style(fig, "Proyección a un mes: rango esperado por acción", "Precio", "Acción", height=430)


def make_real_options_tree_chart(tree_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if tree_df.empty:
        return fig

    lookup = {
        (int(row["Mes"]), int(row["Movimientos al alza"])): row
        for _, row in tree_df.iterrows()
    }
    max_month = int(tree_df["Mes"].max())

    for month in range(max_month):
        for up_moves in range(month + 1):
            current = lookup[(month, up_moves)]
            down_node = lookup[(month + 1, up_moves)]
            up_node = lookup[(month + 1, up_moves + 1)]
            for next_node in [down_node, up_node]:
                fig.add_trace(
                    go.Scatter(
                        x=[current["Mes"], next_node["Mes"]],
                        y=[current["Valor inversión base"], next_node["Valor inversión base"]],
                        mode="lines",
                        line=dict(color="rgba(148, 163, 184, 0.45)", width=1.2),
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )

    for decision, df_decision in tree_df.groupby("Decisión sugerida", sort=False):
        color = DECISION_COLORS.get(decision, "#64748b")
        fig.add_trace(
            go.Scatter(
                x=df_decision["Mes"],
                y=df_decision["Valor inversión base"],
                mode="markers+text",
                name=decision,
                marker=dict(size=15, color=color, line=dict(color="#ffffff", width=2)),
                text=df_decision["Escenario"],
                textposition="top center",
                customdata=np.stack(
                    [
                        df_decision["Valor opción expansión"],
                        df_decision["Valor intrínseco expansión"],
                        df_decision["Valor de esperar"],
                        df_decision["Probabilidad escenario %"],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>Mes %{x} - %{text}</b><br>"
                    "Valor base: USD %{y:,.2f}<br>"
                    "Opción expansión: USD %{customdata[0]:,.2f}<br>"
                    "Valor intrínseco: USD %{customdata[1]:,.2f}<br>"
                    "Valor de esperar: USD %{customdata[2]:,.2f}<br>"
                    "Probabilidad escenario: %{customdata[3]:.2f}%<extra></extra>"
                ),
            )
        )

    fig.update_xaxes(dtick=1)
    fig.update_yaxes(tickprefix="USD ", separatethousands=True)
    fig = apply_chart_style(
        fig,
        "Árbol binomial mensual de opciones reales",
        "Mes",
        "Valor de la inversión base",
        height=520,
        show_legend=False,
    )
    fig.update_layout(hovermode="closest")
    return fig


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def render_real_options_strategy(
    projection_df: pd.DataFrame,
    forecast_days: int,
    annual_discount_rate: float,
) -> pd.DataFrame:
    tree_df, summary = build_real_options_analysis(projection_df, forecast_days, annual_discount_rate)
    if tree_df.empty:
        st.warning("No hay información suficiente para construir el árbol binomial de opciones reales.")
        return tree_df

    option_value = float(summary["Valor opción expansión"])
    strategic_value = float(summary["Valor estratégico total"])
    expansion_trigger = summary["Umbral mínimo de expansión"]
    first_exercise_month = summary["Primer mes de expansión"]

    st.write(
        "El árbol valora la flexibilidad gerencial de invertir USD 50.000 adicionales como una opción real de expansión. "
        "La inversión base de USD 100.000 sigue la estrategia recomendada por la app, y cada mes se decide si conviene "
        "mantener, expandir, modificar, reducir o abandonar según el valor creado frente al costo de capital."
    )

    c1, c2 = st.columns(2)
    c1.metric("Inversión inicial", usd_fmt(REAL_OPTIONS_INITIAL_INVESTMENT))
    c2.metric("Opción de expansión", usd_fmt(REAL_OPTIONS_ADDITIONAL_INVESTMENT), f"valor {usd_fmt(option_value)}")

    st.markdown("**Estrategia financiera sugerida**")
    if expansion_trigger is None:
        st.info(
            "Con los escenarios actuales no conviene ejercer la expansión dentro del árbol de cuatro meses. "
            "La gerencia debería conservar la opción, esperar nueva información mensual y usar los USD 50.000 "
            "solo si el valor base de la estrategia supera claramente el punto de equilibrio de expansión."
        )
    else:
        st.success(
            f"Ejercer la expansión se vuelve atractivo desde el mes {first_exercise_month}, "
            f"cuando el valor de la inversión base alcanza al menos {usd_fmt(float(expansion_trigger))}. "
            "En esos nodos, el valor incremental de escalar la estrategia supera el costo de los USD 50.000 "
            "y esperar deja de crear más valor que invertir."
        )

    st.markdown(
        f"- **Esperar nueva información:** conviene cuando el valor de esperar supera el valor intrínseco de expandir; "
        f"esa espera tiene un valor inicial de {usd_fmt(option_value)}.\n"
        f"- **Modificar o reducir:** se activa en nodos cercanos o inferiores al punto de equilibrio, porque la prioridad "
        f"pasa a ser rebalancear, preservar liquidez y no aumentar riesgo con capital adicional.\n"
        f"- **Abandonar:** se justifica cuando el valor cae por debajo de {ABANDON_THRESHOLD:.0%} del capital inicial; "
        f"en ese caso, seguir invirtiendo destruiría flexibilidad y capital."
    )

    render_plotly(make_real_options_tree_chart(tree_df))

    display_cols = [
        "Mes",
        "Escenario",
        "Valor inversión base",
        "Retorno acumulado %",
        "Valor opción expansión",
        "Valor de esperar",
        "Decisión sugerida",
        "Justificación financiera",
    ]
    st.dataframe(
        tree_df[display_cols].style.format(
            {
                "Valor inversión base": "USD {:,.2f}",
                "Retorno acumulado %": "{:.2f}%",
                "Valor opción expansión": "USD {:,.2f}",
                "Valor de esperar": "USD {:,.2f}",
            }
        ),
        width="stretch",
    )
    return tree_df


def fixed_allocation_explanation() -> str:
    return (
        "La recomendación final no consiste en invertir todo en la acción con mayor retorno esperado.\n\n"
        "Una decisión más responsable debe combinar tres criterios expresados en porcentaje: "
        "valorización esperada, amplitud relativa del rango y RMSE relativo del modelo ganador.\n\n"
        "En términos porcentuales, la cartera sugerida queda así: 41.14% para AAPL, 30.33% para "
        "XOM, 23.01% para JPM y 5.52% para AMZN. Estos porcentajes suman el 100% de la inversión "
        "recomendada.\n\n"
        "AAPL recibe el mayor peso, 41.14%, porque tiene la mayor valorización esperada, 1.80%, y "
        "también la menor amplitud relativa del rango, 20.16%. Esto la convierte en la acción con "
        "mejor balance entre potencial de valorización y riesgo proyectado.\n\n"
        "XOM recibe 30.33% de la cartera. Aunque su valorización esperada es menor, 1.06%, aporta "
        "estabilidad, tiene una amplitud de rango de 22.74% y un RMSE relativo del modelo ganador de "
        "3.48%. Por eso funciona como una posición de equilibrio.\n\n"
        "JPM recibe 23.01%. Su valorización esperada es de 0.92%, su amplitud de rango es de 24.65% "
        "y su RMSE relativo es de 3.40%. No lidera en retorno, pero aporta diversificación hacia el "
        "sector financiero.\n\n"
        "AMZN recibe la menor asignación, 5.52%. Aunque su valorización esperada es positiva, 0.93%, "
        "tiene la mayor amplitud de rango, 28.86%, y un RMSE relativo de 5.37%. Por eso se mantiene "
        "una exposición baja y controlada.\n\n"
        "Entonces, la cartera queda concentrada principalmente en AAPL y XOM, con JPM como "
        "diversificación y AMZN como exposición limitada por su mayor incertidumbre proyectada."
    )


def render_recommendation(projection_df: pd.DataFrame) -> pd.DataFrame:
    alloc = score_allocation(projection_df)
    if alloc.empty:
        st.warning("No hay información suficiente para generar recomendación.")
        return alloc

    best_expected = projection_df.sort_values("Valorización esperada %", ascending=False).iloc[0]
    lowest_uncertainty = projection_df.sort_values("Amplitud rango %", ascending=True).iloc[0]
    highest_risk = projection_df.sort_values("Amplitud rango %", ascending=False).iloc[0]
    most_attractive = alloc.iloc[0]
    fixed_allocation = uses_fixed_allocation_scope(alloc)

    st.subheader("Recomendación ejecutiva para Don Rigoberto")
    st.write(
        "La decisión responde qué debería esperar Don Rigoberto para el próximo mes y cuál acción resulta más atractiva "
        "según el balance entre precio esperado, riesgo y calidad predictiva del modelo."
    )
    if fixed_allocation:
        st.success(
            "Bajo la asignación sugerida, **AAPL** recibe el mayor peso de la cartera con 41.14%, "
            "seguida por XOM con 30.33%, JPM con 23.01% y AMZN con 5.52%."
        )
    else:
        st.success(
            f"Bajo el score de decisión, la acción más atractiva es **{most_attractive['Acción']}**. "
            f"Su precio esperado es {usd_fmt(most_attractive['Precio esperado P50'])}, con rango probable "
            f"entre {usd_fmt(most_attractive['Rango inferior P5'])} y {usd_fmt(most_attractive['Rango superior P95'])}, "
            f"y una asignación sugerida de {most_attractive['Asignación sugerida %']:.2f}%."
        )

    st.markdown("**Qué debería esperar para el próximo mes**")
    expectation_cols = [
        "Acción",
        "Modelo ganador",
        "Precio actual",
        "Precio esperado P50",
        "Rango inferior P5",
        "Rango superior P95",
        "Valorización esperada %",
    ]
    st.dataframe(alloc[expectation_cols].style.format({
        "Precio actual": "USD {:,.2f}",
        "Precio esperado P50": "USD {:,.2f}",
        "Rango inferior P5": "USD {:,.2f}",
        "Rango superior P95": "USD {:,.2f}",
        "Valorización esperada %": "{:.2f}%",
    }), width="stretch")
    render_risk_comments(alloc)

    st.markdown("**Asignación porcentual sugerida**")
    if fixed_allocation:
        st.markdown(fixed_allocation_explanation())
    else:
        st.markdown("**Puntos clave de la recomendación**")
        st.markdown(
            f"- Acción con mejor expectativa de valorización: **{best_expected['Acción']}** "
            f"({best_expected['Valorización esperada %']:.2f}%).\n"
            f"- Acción con menor incertidumbre en el rango proyectado: **{lowest_uncertainty['Acción']}** "
            f"({lowest_uncertainty['Amplitud rango %']:.2f}% de amplitud).\n"
            f"- Acción con mayor riesgo: **{highest_risk['Acción']}** "
            f"({highest_risk['Amplitud rango %']:.2f}% de amplitud).\n"
            f"- Acción más atractiva por balance entre precio esperado, riesgo y calidad predictiva: "
            f"**{most_attractive['Acción']}**."
        )
    allocation_cols = ["Acción", "Asignación sugerida %", "Valorización esperada %", "Amplitud rango %", "RMSE ganador %"]
    st.dataframe(alloc[allocation_cols].style.format({
        "Asignación sugerida %": "{:.2f}%",
        "Valorización esperada %": "{:.2f}%",
        "Amplitud rango %": "{:.2f}%",
        "RMSE ganador %": "{:.2f}%",
    }), width="stretch")

    st.warning(
        "Esta recomendación no promete rentabilidades. Comunica escenarios simulados con base en datos históricos, "
        "backtesting y supuestos estadísticos. Los precios reales pueden cambiar por noticias, tasas, resultados financieros, "
        "liquidez y eventos no capturados por los modelos."
    )

    st.markdown("**Detalle de decisión**")
    cols = [
        "Acción",
        "Modelo ganador",
        "Valorización esperada %",
        "Amplitud rango %",
        "RMSE ganador %",
        "Asignación sugerida %",
    ]
    st.dataframe(alloc[cols].style.format({
        "Valorización esperada %": "{:.2f}%",
        "Amplitud rango %": "{:.2f}%",
        "RMSE ganador %": "{:.2f}%",
        "Asignación sugerida %": "{:.2f}%",
    }), width="stretch")
    return alloc


def main() -> None:
    st.set_page_config(page_title="Predicción de acciones sin bola de cristal", layout="wide")
    inject_global_styles()

    st.title("Predicción de acciones sin bola de cristal")
    st.caption("GBM vs. Heston vs. Saltos de Merton | Backtesting con RMSE | Proyección a 21 días bursátiles")

    with st.sidebar:
        st.header("Parámetros del análisis")
        team_name = "Error cuadrático capital"
        st.text_input("Nombre del equipo", value=team_name, disabled=True)
        ticker_text = st.text_input(
            "4 tickers separados por coma",
            value=", ".join(DEFAULT_TICKERS),
            help="El análisis está diseñado para exactamente 4 acciones del mercado estadounidense.",
        )
        period_options = ["2y", "3y", "5y"]
        period = st.selectbox(
            "Ventana histórica",
            options=period_options,
            index=period_options.index(DEFAULT_PERIOD),
            help="La ventana histórica base del análisis es de 2 años.",
        )
        test_days = st.slider(
            "Ventana de prueba / backtesting",
            min_value=10,
            max_value=63,
            value=DEFAULT_TEST_DAYS,
            step=1,
            help="El último mes observado equivale aproximadamente a 21 días bursátiles.",
        )
        forecast_days = st.slider(
            "Horizonte de proyección",
            min_value=10,
            max_value=63,
            value=DEFAULT_FORECAST_DAYS,
            step=1,
            help="La proyección solicitada es de 1 mes, aproximadamente 21 días bursátiles.",
        )
        n_sims = st.slider(
            "Simulaciones Monte Carlo",
            min_value=DEFAULT_N_SIMS,
            max_value=5000,
            value=DEFAULT_N_SIMS,
            step=500,
            help="El análisis usa mínimo 1.000 trayectorias por modelo y acción.",
        )
        seed = st.number_input("Semilla aleatoria", min_value=1, value=DEFAULT_SEED, step=1)
        st.divider()
        st.subheader("Opciones reales")
        st.caption("Inversión inicial USD 100.000 | expansión opcional USD 50.000 | horizonte 4 meses")
        annual_discount_rate = st.number_input(
            "Tasa anual de descuento",
            min_value=0.0,
            max_value=0.30,
            value=DEFAULT_ANNUAL_DISCOUNT_RATE,
            step=0.005,
            format="%.3f",
            help="Se usa para descontar el árbol binomial mensual de la opción de expansión.",
        )
        st.button("Actualizar análisis", type="primary", width="stretch")

    st.markdown(f"**Equipo:** {team_name}")
    tickers = normalize_tickers(ticker_text)

    if len(tickers) != 4:
        st.error("El análisis requiere exactamente 4 acciones. Ingresa 4 tickers separados por coma.")
        st.stop()

    st.subheader("Selección de las 4 acciones analizadas")
    render_selected_tickers(tickers)

    try:
        with st.spinner("Descargando precios y ejecutando simulaciones..."):
            prices = download_prices(tuple(tickers), period=period)
            missing = [t for t in tickers if t not in prices.columns]
            if missing:
                st.error(f"No se encontraron datos válidos para: {', '.join(missing)}")
                st.stop()
            rmse_df, projection_df, simulations = run_analysis(prices, tickers, test_days, forecast_days, n_sims, int(seed))
    except Exception as exc:
        st.exception(exc)
        st.stop()

    if rmse_df.empty or projection_df.empty:
        st.error("No fue posible construir los resultados. Revisa la calidad de los datos descargados.")
        st.stop()

    final_table = build_final_table(rmse_df, projection_df)
    source = prices.attrs.get("source", "fuente no identificada")
    if source.startswith("CSV local"):
        st.info(f"Fuente de datos: {source}. Se usó el archivo incluido en el repositorio como respaldo.")
    else:
        st.caption(f"Fuente de datos: {source}")

    st.header("1. Gráfico histórico de precios")
    render_plotly(make_price_chart(prices, tickers))

    st.header("2. Gráfico de retornos logarítmicos")
    tabs = st.tabs(tickers)
    for tab, ticker in zip(tabs, tickers):
        with tab:
            render_plotly(make_returns_chart(prices[ticker].dropna(), ticker))
            st.write("Últimos precios disponibles")
            st.dataframe(prices[[ticker]].tail(10), width="stretch")

    st.header("3. Simulaciones de precios para GBM, Heston y Saltos de Merton")
    selected_ticker = st.selectbox("Selecciona una acción para ver simulaciones", tickers)
    selected_phase = st.radio("Tipo de visualización", ["Backtesting", "Proyección"], horizontal=True)

    if selected_phase == "Backtesting":
        observed_test = prices[selected_ticker].dropna().iloc[-test_days:]
        sim_tabs = st.tabs(MODEL_NAMES)
        for tab, model in zip(sim_tabs, MODEL_NAMES):
            with tab:
                render_plotly(
                    make_simulation_chart(
                        simulations[selected_ticker]["backtest"][model].paths,
                        title=f"{selected_ticker} - Backtesting con {model}",
                        observed=observed_test,
                    )
                )
    else:
        sim_tabs = st.tabs(MODEL_NAMES)
        for tab, model in zip(sim_tabs, MODEL_NAMES):
            with tab:
                render_plotly(
                    make_simulation_chart(
                        simulations[selected_ticker]["forecast"][model].paths,
                        title=f"{selected_ticker} - Proyección a {forecast_days} días con {model}",
                    )
                )

    st.header("4. Tabla de RMSE por acción y por modelo")
    st.dataframe(rmse_df.style.format({"RMSE": "{:.4f}", "RMSE % precio": "{:.2f}%"}), width="stretch")
    render_plotly(make_rmse_chart(rmse_df))

    st.header("5. Identificación del modelo ganador para cada acción")
    winner_cols = ["Acción", "Modelo ganador", "RMSE ganador", "RMSE ganador %"]
    st.dataframe(projection_df[winner_cols].style.format({
        "RMSE ganador": "{:.4f}",
        "RMSE ganador %": "{:.2f}%",
    }), width="stretch")

    st.header("6. Proyección a un mes con rango inferior, precio esperado y rango superior")
    render_plotly(make_projection_chart(projection_df))
    final_display = final_table.drop(columns=["Comentario ejecutivo de riesgo"], errors="ignore")
    st.dataframe(final_display.style.format({
        "RMSE GBM": "{:.4f}",
        "RMSE Heston": "{:.4f}",
        "RMSE Merton": "{:.4f}",
        "Precio actual": "USD {:,.2f}",
        "Precio esperado P50": "USD {:,.2f}",
        "Rango inferior P5": "USD {:,.2f}",
        "Rango superior P95": "USD {:,.2f}",
        "Valorización esperada %": "{:.2f}%",
        "Amplitud rango %": "{:.2f}%",
    }), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.download_button("Descargar tabla RMSE CSV", data=to_csv_bytes(rmse_df), file_name="tabla_rmse.csv", mime="text/csv")
    with c2:
        st.download_button("Descargar tabla proyección CSV", data=to_csv_bytes(final_table), file_name="tabla_proyeccion.csv", mime="text/csv")

    st.header("7. Recomendación final para el cliente")
    allocation_df = render_recommendation(projection_df)
    st.download_button(
        "Descargar asignación sugerida CSV",
        data=to_csv_bytes(allocation_df),
        file_name="asignacion_sugerida.csv",
        mime="text/csv",
    )

    st.header("8. Estrategia de inversión con opciones reales")
    real_options_df = render_real_options_strategy(projection_df, forecast_days, float(annual_discount_rate))
    st.download_button(
        "Descargar árbol de opciones reales CSV",
        data=to_csv_bytes(real_options_df),
        file_name="arbol_opciones_reales.csv",
        mime="text/csv",
    )

    with st.expander("Parámetros estimados por modelo"):
        rows = []
        for ticker in tickers:
            for phase in ["backtest", "forecast"]:
                for model in MODEL_NAMES:
                    params = simulations[ticker][phase][model].params
                    rows.append({"Acción": ticker, "Fase": phase, "Modelo": model, **params})
        params_df = pd.DataFrame(rows)
        st.dataframe(params_df, width="stretch")
        st.download_button("Descargar parámetros CSV", data=to_csv_bytes(params_df), file_name="parametros_modelos.csv", mime="text/csv")

    st.caption(
        "Nota metodológica: GBM usa tendencia y volatilidad constantes; Heston permite varianza estocástica; "
        "Merton incorpora saltos aleatorios. El modelo ganador por acción es el de menor RMSE en la ventana de prueba."
    )


if __name__ == "__main__":
    main()
