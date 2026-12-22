from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional
import pandas as pd

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None


@dataclass(frozen=True)
class CEFCandidate:
    ticker: str
    name: str
    inception_year: int
    frequency: str
    num_securities: int
    nav: float
    market_price: float
    distribution_rate_pct: float
    ttm_yield_pct: float
    roc_pct: float
    nii_covers_payouts: bool
    notes: str


# Verified December 2026 baseline candidates (excluded automatically if already owned)
CANDIDATE_UNIVERSE: list[CEFCandidate] = [
    CEFCandidate(
        ticker="EVT",
        name="Eaton Vance Tax-Advantaged Dividend Income",
        inception_year=2003,
        frequency="Monthly",
        num_securities=156,
        nav=28.84,
        market_price=26.27,
        distribution_rate_pct=8.67,
        ttm_yield_pct=7.90,
        roc_pct=0.0,
        nii_covers_payouts=False,
        notes="Low ROC; watch 19(a) mix",
    ),
    CEFCandidate(
        ticker="HTD",
        name="John Hancock Tax-Advantaged Dividend Income",
        inception_year=2004,
        frequency="Monthly",
        num_securities=144,
        nav=24.27,
        market_price=21.59,
        distribution_rate_pct=8.78,
        ttm_yield_pct=7.81,
        roc_pct=12.0,
        nii_covers_payouts=False,
        notes="Utilities/preferreds; 33% lev.",
    ),
    CEFCandidate(
        ticker="EOI",
        name="Eaton Vance Enhanced Equity Income",
        inception_year=2004,
        frequency="Monthly",
        num_securities=56,
        nav=19.46,
        market_price=17.52,
        distribution_rate_pct=9.05,
        ttm_yield_pct=8.08,
        roc_pct=15.0,
        nii_covers_payouts=False,
        notes="0% leverage; covered calls",
    ),
    CEFCandidate(
        ticker="BST",
        name="BlackRock Science and Technology Trust",
        inception_year=2014,
        frequency="Monthly",
        num_securities=102,
        nav=46.41,
        market_price=44.11,
        distribution_rate_pct=6.80,
        ttm_yield_pct=7.55,
        roc_pct=22.8,
        nii_covers_payouts=False,
        notes="1.5% lev.; higher ROC %",
    ),
    CEFCandidate(
        ticker="PTY",
        name="PIMCO Corporate & Income Opportunity",
        inception_year=2002,
        frequency="Monthly",
        num_securities=350,
        nav=10.58,
        market_price=10.17,
        distribution_rate_pct=13.47,
        ttm_yield_pct=13.39,
        roc_pct=0.0,
        nii_covers_payouts=True,
        notes="Credit/HY; check leverage",
    ),
]


def _fetch_live_price_and_ttm_yield(
    ticker: str,
    fallback_price: float,
    fallback_ttm: float,
) -> tuple[float, float, str]:
    """Fetch latest close and trailing 12-month dividend yield from yfinance."""
    if yf is None:
        return fallback_price, fallback_ttm, "snapshot"
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period="5d")
        if hist is not None and not hist.empty and not hist["Close"].dropna().empty:
            price = float(hist["Close"].dropna().iloc[-1])
            source = "live"
        else:
            price = fallback_price
            source = "snapshot"

        divs = t.dividends
        if divs is not None and not divs.empty:
            cutoff = pd.Timestamp.now(tz=divs.index.tz) - pd.DateOffset(years=1)
            ttm_div = float(divs[divs.index >= cutoff].sum())
            ttm_yield = (
                (ttm_div / price) * 100.0
                if price > 0 and ttm_div > 0
                else fallback_ttm
            )
        else:
            ttm_yield = fallback_ttm

        return round(price, 2), round(ttm_yield, 2), source
    except Exception:
        return fallback_price, fallback_ttm, "snapshot"


def get_unowned_cef_candidates(
    owned_tickers: Iterable[str],
    limit: int = 5,
    min_inception_year: Optional[int] = 2016,
    require_discount: bool = True,
    min_securities: int = 50,
    refresh_live_prices: bool = False,
) -> pd.DataFrame:
    """Return up to `limit` qualifying CEFs not currently held in `owned_tickers`."""
    owned_set = {str(x).strip().upper() for x in owned_tickers if x}
    rows: list[dict] = []

    for c in CANDIDATE_UNIVERSE:
        if c.ticker.upper() in owned_set:
            continue
        if c.num_securities < min_securities:
            continue
        if min_inception_year is not None and c.inception_year > min_inception_year:
            continue

        if refresh_live_prices:
            price, ttm_yield, source = _fetch_live_price_and_ttm_yield(
                c.ticker, c.market_price, c.ttm_yield_pct
            )
        else:
            price, ttm_yield, source = c.market_price, c.ttm_yield_pct, "snapshot"

        discount_pct = ((price / c.nav) - 1.0) * 100.0 if c.nav > 0 else 0.0
        if require_discount and discount_pct >= 0:
            continue

        rows.append(
            {
                "Ticker": c.ticker,
                "Fund": c.name,
                "TTM Yield %": round(ttm_yield, 2),
                "Distribution Rate": round(c.distribution_rate_pct, 2),
                "Current Price": round(price, 2),
                "Discount to NAV": round(discount_pct, 2),
                "NII > Payouts (ROC %)": f"{'Yes' if c.nii_covers_payouts else 'No'} ({c.roc_pct:.1f}%)",
                "Inception Year": c.inception_year,
                "# of Securities": c.num_securities,
                "Distribution Frequency": c.frequency,
                "Price Source": source,
                "Notes": c.notes,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    return (
        df.sort_values(
            by=["Discount to NAV", "Distribution Rate"],
            ascending=[True, False],
        )
        .head(limit)
        .reset_index(drop=True)
    )
