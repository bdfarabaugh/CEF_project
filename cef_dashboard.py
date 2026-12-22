import io
import json
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import gspread
import pandas as pd
import streamlit as st
import yfinance as yf
from google.oauth2.service_account import Credentials

try:
    from cef_screener import get_unowned_cef_candidates
except ImportError:  # Fallback if cef_screener.py is not beside cef_dashboard.py
    def get_unowned_cef_candidates(
        owned_tickers: List[str],
        limit: int = 5,
        min_inception_year: Optional[int] = 2016,
        require_discount: bool = True,
        min_securities: int = 50,
        refresh_live_prices: bool = False,
    ) -> pd.DataFrame:
        owned_set = {str(t).strip().upper() for t in owned_tickers}
        seed = [
            {
                "Ticker": "EVT",
                "Fund": "Eaton Vance Tax-Advantaged Dividend Income",
                "TTM Yield %": 7.90,
                "Distribution Rate": 8.67,
                "Current Price": 26.27,
                "Discount to NAV": -8.91,
                "NII > Payouts (ROC %)": "No (0.0%)",
                "Inception Year": 2003,
                "# of Securities": 156,
                "Distribution Frequency": "Monthly",
                "Price Source": "snapshot",
                "Notes": "Low ROC; watch 19(a) mix",
                "_nav": 28.84,
            },
            {
                "Ticker": "HTD",
                "Fund": "John Hancock Tax-Advantaged Dividend Income",
                "TTM Yield %": 7.81,
                "Distribution Rate": 8.78,
                "Current Price": 21.59,
                "Discount to NAV": -11.04,
                "NII > Payouts (ROC %)": "No (12.0%)",
                "Inception Year": 2004,
                "# of Securities": 144,
                "Distribution Frequency": "Monthly",
                "Price Source": "snapshot",
                "Notes": "Utilities/preferreds; 33% lev.",
                "_nav": 24.27,
            },
            {
                "Ticker": "EOI",
                "Fund": "Eaton Vance Enhanced Equity Income",
                "TTM Yield %": 8.08,
                "Distribution Rate": 9.05,
                "Current Price": 17.52,
                "Discount to NAV": -9.97,
                "NII > Payouts (ROC %)": "No (15.0%)",
                "Inception Year": 2004,
                "# of Securities": 56,
                "Distribution Frequency": "Monthly",
                "Price Source": "snapshot",
                "Notes": "0% leverage; covered calls",
                "_nav": 19.46,
            },
            {
                "Ticker": "BST",
                "Fund": "BlackRock Science and Technology Trust",
                "TTM Yield %": 7.55,
                "Distribution Rate": 6.80,
                "Current Price": 44.11,
                "Discount to NAV": -4.96,
                "NII > Payouts (ROC %)": "No (22.8%)",
                "Inception Year": 2014,
                "# of Securities": 102,
                "Distribution Frequency": "Monthly",
                "Price Source": "snapshot",
                "Notes": "1.5% lev.; higher ROC %",
                "_nav": 46.41,
            },
            {
                "Ticker": "PTY",
                "Fund": "PIMCO Corporate & Income Opportunity",
                "TTM Yield %": 13.39,
                "Distribution Rate": 13.47,
                "Current Price": 10.17,
                "Discount to NAV": -3.88,
                "NII > Payouts (ROC %)": "Yes (0.0%)",
                "Inception Year": 2002,
                "# of Securities": 350,
                "Distribution Frequency": "Monthly",
                "Price Source": "snapshot",
                "Notes": "Credit/HY; check leverage",
                "_nav": 10.58,
            },
        ]
        rows = []
        for item in seed:
            tk = item["Ticker"]
            if tk in owned_set or item["# of Securities"] < min_securities:
                continue
            if min_inception_year is not None and item["Inception Year"] > min_inception_year:
                continue
            price = float(item["Current Price"])
            ttm_yield = float(item["TTM Yield %"])
            source = "snapshot"
            if refresh_live_prices:
                mkt = fetch_market_data([tk]).get(tk, {})
                if mkt.get("price") and mkt["price"] > 0:
                    price = round(float(mkt["price"]), 2)
                    source = "live"
                    if mkt.get("ttm_div_per_share", 0.0) > 0:
                        ttm_yield = round((float(mkt["ttm_div_per_share"]) / price) * 100.0, 2)
            disc = ((price / float(item["_nav"])) - 1.0) * 100.0
            if require_discount and disc >= 0:
                continue
            rows.append({
                "Ticker": tk,
                "Fund": item["Fund"],
                "TTM Yield %": ttm_yield,
                "Distribution Rate": item["Distribution Rate"],
                "Current Price": price,
                "Discount to NAV": round(disc, 2),
                "NII > Payouts (ROC %)": item["NII > Payouts (ROC %)"],
                "Inception Year": item["Inception Year"],
                "# of Securities": item["# of Securities"],
                "Distribution Frequency": item["Distribution Frequency"],
                "Price Source": source,
                "Notes": item["Notes"],
            })
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        return df.sort_values(by=["Discount to NAV", "Distribution Rate"], ascending=[True, False]).head(limit).reset_index(drop=True)

DEFAULT_INITIAL_CAPITAL = 100_000.0
TARGET_WEIGHT = 0.05  # 5.0% target weight per CEF
DEFAULT_DRIFT_BAND_PCT = 1.00  # Flag positions drifting more than +/- 1.00% from 5.00%
REFRESH_INTERVAL_SECONDS = 3600  # 1x per hour
MAX_HISTORY_POINTS = 5000

META_HEADERS = ["key", "value"]
POSITIONS_HEADERS = [
    "ticker",
    "shares",
    "avg_cost",
    "distributions_received",
    "last_price",
    "last_div_date",
    "ttm_div_per_share",
]
HISTORY_HEADERS = [
    "timestamp",
    "event",
    "total_value",
    "invested_value",
    "cash",
    "cumulative_distributions",
]
LEDGER_HEADERS = [
    "timestamp",
    "type",
    "ticker",
    "shares",
    "price",
    "amount",
    "ex_date",
    "div_per_share",
    "realized_pnl",
]

DEFAULT_CEF_UNIVERSE: List[str] = [
    "ARDC", "BGH", "BDJ", "UTF", "UTG",
    "ETV", "BUI", "EXG", "HYT", "PDI",
    "EFR", "RQI", "USA", "ADX", "MUI",
    "PFK", "DLY", "HQH", "NVG", "NEA",
]

st.set_page_config(
    page_title="CEF Virtual Income Portfolio",
    page_icon="📈",
    layout="wide",
)


def utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _detect_excel_engine() -> Optional[str]:
    for engine_name in ("openpyxl", "xlsxwriter"):
        try:
            __import__(engine_name)
            return engine_name
        except ImportError:
            continue
    return None


def compute_ttm_div_per_share(div_records: List[Tuple[str, float]]) -> float:
    """Sum ex-dividend payouts per share over the trailing 365 days."""
    if not div_records:
        return 0.0
    cutoff_str = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
    ttm_sum = sum(amt for dt_str, amt in div_records if dt_str >= cutoff_str and amt > 0)
    return round(float(ttm_sum), 6)


def build_combined_csv_bytes(
    df_holdings: pd.DataFrame,
    df_distributions: pd.DataFrame,
    df_ledger: pd.DataFrame,
    df_history: pd.DataFrame,
    summary_meta: Dict[str, Any],
    df_screener: Optional[pd.DataFrame] = None,
) -> bytes:
    """Build a single CSV containing Summary, Holdings, Screener, History, Distributions, and Full Ledger."""
    buf = io.StringIO()

    buf.write("=== PORTFOLIO SUMMARY ===\n")
    pd.DataFrame([summary_meta]).to_csv(buf, index=False)
    buf.write("\n")

    buf.write("=== HOLDINGS ===\n")
    if not df_holdings.empty:
        df_holdings.to_csv(buf, index=False)
    else:
        buf.write("No active holdings\n")
    buf.write("\n")

    buf.write("=== UNOWNED CEF CANDIDATES ===\n")
    if df_screener is not None and not df_screener.empty:
        df_screener.to_csv(buf, index=False)
    else:
        buf.write("No screener candidates\n")
    buf.write("\n")

    buf.write("=== HISTORICAL SNAPSHOTS ===\n")
    if not df_history.empty:
        df_history.to_csv(buf, index=False)
    else:
        buf.write("No historical snapshots recorded\n")
    buf.write("\n")

    buf.write("=== DISTRIBUTION HISTORY ===\n")
    if not df_distributions.empty:
        df_distributions.to_csv(buf, index=False)
    else:
        buf.write("No distributions recorded\n")
    buf.write("\n")

    buf.write("=== FULL TRANSACTION LEDGER ===\n")
    if not df_ledger.empty:
        df_ledger.to_csv(buf, index=False)
    else:
        buf.write("No ledger entries recorded\n")

    return buf.getvalue().encode("utf-8-sig")


def build_excel_bytes(
    df_holdings: pd.DataFrame,
    df_distributions: pd.DataFrame,
    df_ledger: pd.DataFrame,
    df_history: pd.DataFrame,
    summary_meta: Dict[str, Any],
    engine_name: str,
    df_screener: Optional[pd.DataFrame] = None,
) -> bytes:
    """Build a multi-sheet Excel (.xlsx) workbook in memory."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine=engine_name) as writer:
        pd.DataFrame([summary_meta]).to_excel(writer, sheet_name="Summary", index=False)
        (df_holdings if not df_holdings.empty else pd.DataFrame({"Info": ["No active holdings"]})).to_excel(
            writer, sheet_name="Holdings", index=False
        )
        (
            df_screener
            if df_screener is not None and not df_screener.empty
            else pd.DataFrame({"Info": ["No screener candidates"]})
        ).to_excel(writer, sheet_name="Screener", index=False)
        (df_history if not df_history.empty else pd.DataFrame({"Info": ["No historical snapshots"]})).to_excel(
            writer, sheet_name="History", index=False
        )
        (df_distributions if not df_distributions.empty else pd.DataFrame({"Info": ["No distributions"]})).to_excel(
            writer, sheet_name="Distributions", index=False
        )
        (df_ledger if not df_ledger.empty else pd.DataFrame({"Info": ["No ledger entries"]})).to_excel(
            writer, sheet_name="Full Ledger", index=False
        )
    output.seek(0)
    return output.getvalue()


def fetch_market_data(tickers: List[str]) -> Dict[str, Dict[str, Any]]:
    """Fetch latest price, dividend history, and trailing 12-month dividend sum via yfinance."""
    results: Dict[str, Dict[str, Any]] = {}
    unique_tickers = sorted(set(t.upper().strip() for t in tickers if t.strip()))
    if not unique_tickers:
        return results

    batch = yf.Tickers(" ".join(unique_tickers))
    for symbol in unique_tickers:
        try:
            tk = batch.tickers.get(symbol) or yf.Ticker(symbol)
            price = None

            hist = tk.history(period="5d", interval="1h")
            if hist is not None and not hist.empty and "Close" in hist.columns:
                closes = hist["Close"].dropna()
                if not closes.empty:
                    price = float(closes.iloc[-1])

            if price is None:
                daily = tk.history(period="5d", interval="1d")
                if daily is not None and not daily.empty and "Close" in daily.columns:
                    closes = daily["Close"].dropna()
                    if not closes.empty:
                        price = float(closes.iloc[-1])

            divs = tk.dividends
            div_records: List[Tuple[str, float]] = []
            if divs is not None and not divs.empty:
                for dt_idx, amt in divs.items():
                    amt_val = float(amt)
                    if amt_val > 0:
                        dt_key = pd.Timestamp(dt_idx).strftime("%Y-%m-%d")
                        div_records.append((dt_key, amt_val))

            ttm_div = compute_ttm_div_per_share(div_records)
            results[symbol] = {
                "price": price,
                "dividends": div_records,
                "ttm_div_per_share": ttm_div,
            }
        except Exception as exc:
            print(f"[Warn] Failed fetching {symbol}: {exc}")
            results[symbol] = {"price": None, "dividends": [], "ttm_div_per_share": 0.0}

    return results


class GoogleSheetsStore:
    """Persists portfolio meta, positions, history, and ledger in a Google Sheet via gspread."""

    def __init__(self) -> None:
        if "gcp_service_account" not in st.secrets or "gsheets" not in st.secrets:
            raise RuntimeError(
                "Missing [gcp_service_account] or [gsheets] in st.secrets. "
                "Add them to .streamlit/secrets.toml locally or to Streamlit Community Cloud Secrets."
            )

        scopes = [
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/drive",
        ]
        sa_info = dict(st.secrets["gcp_service_account"])
        creds = Credentials.from_service_account_info(sa_info, scopes=scopes)
        self.client = gspread.authorize(creds)

        gs_cfg = st.secrets["gsheets"]
        if "spreadsheet_id" in gs_cfg and str(gs_cfg["spreadsheet_id"]).strip():
            self.spreadsheet = self.client.open_by_key(str(gs_cfg["spreadsheet_id"]).strip())
        elif "spreadsheet_url" in gs_cfg and str(gs_cfg["spreadsheet_url"]).strip():
            self.spreadsheet = self.client.open_by_url(str(gs_cfg["spreadsheet_url"]).strip())
        else:
            raise RuntimeError("Set gsheets.spreadsheet_id or gsheets.spreadsheet_url in st.secrets.")

        self.ws_meta = self._get_or_create_ws("meta", META_HEADERS)
        self.ws_positions = self._get_or_create_ws("positions", POSITIONS_HEADERS)
        self.ws_history = self._get_or_create_ws("history", HISTORY_HEADERS)
        self.ws_ledger = self._get_or_create_ws("ledger", LEDGER_HEADERS)

    def _get_or_create_ws(self, title: str, headers: List[str]) -> gspread.Worksheet:
        try:
            ws = self.spreadsheet.worksheet(title)
        except gspread.WorksheetNotFound:
            ws = self.spreadsheet.add_worksheet(title=title, rows=500, cols=max(10, len(headers) + 2))
            ws.update("A1", [headers])
            return ws

        existing = ws.get_all_values()
        if not existing:
            ws.update("A1", [headers])
        elif existing[0] != headers:
            ws.update("A1", [headers])
        return ws

    @staticmethod
    def _to_float(val: Any, default: float = 0.0) -> float:
        if val is None or val == "":
            return default
        try:
            return float(val)
        except (ValueError, TypeError):
            return default

    def load_state(self) -> Optional[Dict[str, Any]]:
        meta_rows = self.ws_meta.get_all_records(expected_headers=META_HEADERS)
        if not meta_rows:
            return None

        meta_map: Dict[str, str] = {}
        for r in meta_rows:
            k = str(r.get("key", "")).strip()
            if k:
                meta_map[k] = str(r.get("value", "")).strip()

        if "cash" not in meta_map or "initial_capital" not in meta_map:
            return None

        pos_rows = self.ws_positions.get_all_records(expected_headers=POSITIONS_HEADERS)
        positions: Dict[str, Dict[str, Any]] = {}
        for r in pos_rows:
            tk = str(r.get("ticker", "")).strip().upper()
            if not tk:
                continue
            last_div = str(r.get("last_div_date", "")).strip()
            positions[tk] = {
                "shares": self._to_float(r.get("shares"), 0.0),
                "avg_cost": self._to_float(r.get("avg_cost"), 0.0),
                "distributions_received": self._to_float(r.get("distributions_received"), 0.0),
                "last_price": self._to_float(r.get("last_price"), 0.0),
                "last_div_date": last_div if last_div else None,
                "ttm_div_per_share": self._to_float(r.get("ttm_div_per_share"), 0.0),
            }

        hist_rows = self.ws_history.get_all_records(expected_headers=HISTORY_HEADERS)
        history: List[Dict[str, Any]] = []
        for r in hist_rows:
            ts = str(r.get("timestamp", "")).strip()
            if not ts:
                continue
            history.append({
                "timestamp": ts,
                "event": str(r.get("event", "")).strip(),
                "total_value": self._to_float(r.get("total_value"), 0.0),
                "invested_value": self._to_float(r.get("invested_value"), 0.0),
                "cash": self._to_float(r.get("cash"), 0.0),
                "cumulative_distributions": self._to_float(r.get("cumulative_distributions"), 0.0),
            })

        ledger_rows = self.ws_ledger.get_all_records(expected_headers=LEDGER_HEADERS)
        ledger: List[Dict[str, Any]] = []
        for r in ledger_rows:
            ts = str(r.get("timestamp", "")).strip()
            if not ts:
                continue
            ex_dt = str(r.get("ex_date", "")).strip()
            div_ps_raw = str(r.get("div_per_share", "")).strip()
            pnl_raw = str(r.get("realized_pnl", "")).strip()
            ledger.append({
                "timestamp": ts,
                "type": str(r.get("type", "")).strip(),
                "ticker": str(r.get("ticker", "")).strip().upper(),
                "shares": self._to_float(r.get("shares"), 0.0),
                "price": self._to_float(r.get("price"), 0.0),
                "amount": self._to_float(r.get("amount"), 0.0),
                "ex_date": ex_dt if ex_dt else None,
                "div_per_share": self._to_float(div_ps_raw) if div_ps_raw != "" else None,
                "realized_pnl": self._to_float(pnl_raw) if pnl_raw != "" else None,
            })

        return {
            "created_at": meta_map.get("created_at", utc_now_str()),
            "last_refresh": meta_map.get("last_refresh", utc_now_str()),
            "last_saved": meta_map.get("last_saved", utc_now_str()),
            "initial_capital": self._to_float(meta_map.get("initial_capital"), DEFAULT_INITIAL_CAPITAL),
            "cash": round(self._to_float(meta_map.get("cash"), 0.0), 2),
            "positions": positions,
            "history": history,
            "ledger": ledger,
        }

    @staticmethod
    def _replace_worksheet_rows(ws: gspread.Worksheet, headers: List[str], rows: List[List[Any]]) -> None:
        ws.clear()
        payload = [headers] + rows
        ws.update("A1", payload, value_input_option="USER_ENTERED")

    def save_state(self, state: Dict[str, Any]) -> None:
        state["last_saved"] = utc_now_str()

        meta_rows = [
            ["created_at", str(state.get("created_at", ""))],
            ["last_refresh", str(state.get("last_refresh", ""))],
            ["last_saved", str(state.get("last_saved", ""))],
            ["initial_capital", round(float(state.get("initial_capital", DEFAULT_INITIAL_CAPITAL)), 2)],
            ["cash", round(float(state.get("cash", 0.0)), 2)],
        ]

        pos_rows: List[List[Any]] = []
        for tk in sorted(state.get("positions", {}).keys()):
            p = state["positions"][tk]
            pos_rows.append([
                tk,
                round(float(p.get("shares", 0.0)), 6),
                round(float(p.get("avg_cost", 0.0)), 4),
                round(float(p.get("distributions_received", 0.0)), 4),
                round(float(p.get("last_price", 0.0)), 4),
                p.get("last_div_date") or "",
                round(float(p.get("ttm_div_per_share", 0.0)), 6),
            ])

        hist_slice = state.get("history", [])[-MAX_HISTORY_POINTS:]
        hist_rows: List[List[Any]] = [
            [
                h.get("timestamp", ""),
                h.get("event", ""),
                round(float(h.get("total_value", 0.0)), 2),
                round(float(h.get("invested_value", 0.0)), 2),
                round(float(h.get("cash", 0.0)), 2),
                round(float(h.get("cumulative_distributions", 0.0)), 2),
            ]
            for h in hist_slice
        ]

        ledger_rows: List[List[Any]] = [
            [
                e.get("timestamp", ""),
                e.get("type", ""),
                e.get("ticker", ""),
                round(float(e.get("shares", 0.0)), 6),
                round(float(e.get("price", 0.0)), 4),
                round(float(e.get("amount", 0.0)), 2),
                e.get("ex_date") or "",
                "" if e.get("div_per_share") is None else round(float(e["div_per_share"]), 6),
                "" if e.get("realized_pnl") is None else round(float(e["realized_pnl"]), 2),
            ]
            for e in state.get("ledger", [])
        ]

        self._replace_worksheet_rows(self.ws_meta, META_HEADERS, meta_rows)
        self._replace_worksheet_rows(self.ws_positions, POSITIONS_HEADERS, pos_rows)
        self._replace_worksheet_rows(self.ws_history, HISTORY_HEADERS, hist_rows)
        self._replace_worksheet_rows(self.ws_ledger, LEDGER_HEADERS, ledger_rows)


class CEFPortfolioEngine:
    def __init__(self, store: GoogleSheetsStore, initial_capital: float = DEFAULT_INITIAL_CAPITAL):
        self.store = store
        self.initial_capital = initial_capital
        self.lock = threading.RLock()
        self.restored_from_sheets = False
        self.state = self._load_or_initialize()

    def _compute_totals(self, state: Dict[str, Any]) -> Tuple[float, float, float]:
        invested = 0.0
        cum_dists = 0.0
        for pos in state.get("positions", {}).values():
            shares = float(pos.get("shares", 0.0))
            px = float(pos.get("last_price") or pos.get("avg_cost") or 0.0)
            invested += shares * px
            cum_dists += float(pos.get("distributions_received", 0.0))
        cash = float(state.get("cash", 0.0))
        return round(invested + cash, 2), round(invested, 2), round(cum_dists, 2)

    def _append_history_point(
        self,
        state: Dict[str, Any],
        event: str,
        timestamp: Optional[str] = None,
    ) -> None:
        ts = timestamp or utc_now_str()
        total_equity, invested_val, cum_dists = self._compute_totals(state)
        cash_val = round(float(state.get("cash", 0.0)), 2)

        history: List[Dict[str, Any]] = state.setdefault("history", [])
        point = {
            "timestamp": ts,
            "event": event,
            "total_value": total_equity,
            "invested_value": invested_val,
            "cash": cash_val,
            "cumulative_distributions": cum_dists,
        }

        if history and history[-1].get("timestamp") == ts and history[-1].get("event") == event:
            history[-1] = point
        else:
            history.append(point)
            if len(history) > MAX_HISTORY_POINTS:
                del history[: len(history) - MAX_HISTORY_POINTS]

    def _load_or_initialize(self) -> Dict[str, Any]:
        with self.lock:
            loaded = self.store.load_state()
            if loaded is not None:
                self.restored_from_sheets = True
                if not loaded.get("history"):
                    self._append_history_point(loaded, event="RESTORE_SYNC")
                    self.store.save_state(loaded)
                return loaded

            per_fund_budget = self.initial_capital * TARGET_WEIGHT
            market_data = fetch_market_data(DEFAULT_CEF_UNIVERSE)

            positions: Dict[str, Dict[str, Any]] = {}
            spent = 0.0
            now_str = utc_now_str()
            ledger: List[Dict[str, Any]] = []

            for ticker in DEFAULT_CEF_UNIVERSE:
                info = market_data.get(ticker, {})
                price = info.get("price")
                if price is None or price <= 0:
                    continue
                if spent + per_fund_budget > self.initial_capital + 1e-6:
                    break

                shares = per_fund_budget / price
                spent += per_fund_budget
                divs = info.get("dividends", [])
                baseline_div_date = divs[-1][0] if divs else None

                positions[ticker] = {
                    "shares": shares,
                    "avg_cost": price,
                    "distributions_received": 0.0,
                    "last_price": price,
                    "last_div_date": baseline_div_date,
                    "ttm_div_per_share": info.get("ttm_div_per_share", 0.0),
                }
                ledger.append({
                    "timestamp": now_str,
                    "type": "INITIAL_BUY",
                    "ticker": ticker,
                    "shares": round(shares, 6),
                    "price": round(price, 4),
                    "amount": round(per_fund_budget, 2),
                    "ex_date": None,
                    "div_per_share": None,
                    "realized_pnl": None,
                })

            state: Dict[str, Any] = {
                "created_at": now_str,
                "last_refresh": now_str,
                "last_saved": now_str,
                "initial_capital": self.initial_capital,
                "cash": round(self.initial_capital - spent, 2),
                "positions": positions,
                "ledger": ledger,
                "history": [],
            }
            self._append_history_point(state, event="INIT", timestamp=now_str)
            self.store.save_state(state)
            return state

    def force_save(self) -> None:
        with self.lock:
            self._append_history_point(self.state, event="MANUAL_SAVE")
            self.store.save_state(self.state)

    def reset_portfolio(self, new_initial_capital: float, custom_tickers: Optional[List[str]] = None) -> None:
        with self.lock:
            tickers = custom_tickers if custom_tickers else DEFAULT_CEF_UNIVERSE
            per_fund_budget = new_initial_capital * TARGET_WEIGHT
            market_data = fetch_market_data(tickers)

            positions: Dict[str, Dict[str, Any]] = {}
            spent = 0.0
            now_str = utc_now_str()
            ledger: List[Dict[str, Any]] = []

            for ticker in tickers:
                ticker = ticker.upper().strip()
                info = market_data.get(ticker, {})
                price = info.get("price")
                if not price or price <= 0:
                    continue
                if spent + per_fund_budget > new_initial_capital + 1e-6:
                    break

                shares = per_fund_budget / price
                spent += per_fund_budget
                divs = info.get("dividends", [])
                baseline_div_date = divs[-1][0] if divs else None

                positions[ticker] = {
                    "shares": shares,
                    "avg_cost": price,
                    "distributions_received": 0.0,
                    "last_price": price,
                    "last_div_date": baseline_div_date,
                    "ttm_div_per_share": info.get("ttm_div_per_share", 0.0),
                }
                ledger.append({
                    "timestamp": now_str,
                    "type": "INITIAL_BUY",
                    "ticker": ticker,
                    "shares": round(shares, 6),
                    "price": round(price, 4),
                    "amount": round(per_fund_budget, 2),
                    "ex_date": None,
                    "div_per_share": None,
                    "realized_pnl": None,
                })

            self.state = {
                "created_at": now_str,
                "last_refresh": now_str,
                "last_saved": now_str,
                "initial_capital": new_initial_capital,
                "cash": round(new_initial_capital - spent, 2),
                "positions": positions,
                "ledger": ledger,
                "history": [],
            }
            self._append_history_point(self.state, event="RESET_INIT", timestamp=now_str)
            self.store.save_state(self.state)

    def refresh_prices_and_distributions(self) -> float:
        with self.lock:
            tracked_tickers = list(self.state["positions"].keys())
            market_data = fetch_market_data(tracked_tickers)
            now_str = utc_now_str()
            new_cash_added = 0.0

            for ticker, pos in self.state["positions"].items():
                info = market_data.get(ticker, {})
                latest_price = info.get("price")
                if latest_price is not None and latest_price > 0:
                    pos["last_price"] = latest_price

                if "ttm_div_per_share" in info:
                    pos["ttm_div_per_share"] = info["ttm_div_per_share"]

                shares = pos["shares"]
                if shares > 0:
                    last_div_date = pos.get("last_div_date")
                    for div_date, div_per_share in info.get("dividends", []):
                        if last_div_date is None or div_date > last_div_date:
                            payout = shares * div_per_share
                            self.state["cash"] = round(self.state["cash"] + payout, 4)
                            pos["distributions_received"] = round(
                                pos["distributions_received"] + payout, 4
                            )
                            pos["last_div_date"] = div_date
                            new_cash_added += payout
                            self.state["ledger"].append({
                                "timestamp": now_str,
                                "type": "DISTRIBUTION_TO_CASH",
                                "ticker": ticker,
                                "shares": round(shares, 6),
                                "price": round(pos["last_price"], 4),
                                "amount": round(payout, 2),
                                "ex_date": div_date,
                                "div_per_share": round(div_per_share, 6),
                                "realized_pnl": None,
                            })

            self.state["cash"] = round(self.state["cash"], 2)
            self.state["last_refresh"] = now_str
            event_tag = "DISTRIBUTION_SWEEP" if new_cash_added > 0 else "PRICE_REFRESH"
            self._append_history_point(self.state, event=event_tag, timestamp=now_str)
            self.store.save_state(self.state)
            return round(new_cash_added, 2)

    def buy_cef(self, ticker: str, dollar_amount: float) -> Tuple[bool, str]:
        ticker = ticker.upper().strip()
        if not ticker:
            return False, "Please enter a valid CEF ticker."
        if dollar_amount <= 0:
            return False, "Dollar amount must be greater than $0."

        with self.lock:
            cash = self.state["cash"]
            if dollar_amount > cash + 1e-6:
                return False, f"Insufficient Cash balance (${cash:,.2f} available)."

            data = fetch_market_data([ticker]).get(ticker, {})
            price = data.get("price") or self.state["positions"].get(ticker, {}).get("last_price")
            if not price or price <= 0:
                return False, f"Could not retrieve a valid market price for {ticker}."

            added_shares = dollar_amount / price
            ttm_div = data.get("ttm_div_per_share", 0.0)
            pos = self.state["positions"].get(ticker)
            if pos is None:
                divs = data.get("dividends", [])
                baseline_div_date = divs[-1][0] if divs else None
                self.state["positions"][ticker] = {
                    "shares": added_shares,
                    "avg_cost": price,
                    "distributions_received": 0.0,
                    "last_price": price,
                    "last_div_date": baseline_div_date,
                    "ttm_div_per_share": ttm_div,
                }
            else:
                old_shares = pos["shares"]
                old_cost_total = old_shares * pos["avg_cost"]
                new_shares = old_shares + added_shares
                pos["avg_cost"] = (old_cost_total + dollar_amount) / new_shares if new_shares > 0 else 0.0
                pos["shares"] = new_shares
                pos["last_price"] = price
                if ttm_div > 0 or "ttm_div_per_share" not in pos:
                    pos["ttm_div_per_share"] = ttm_div

            now_str = utc_now_str()
            self.state["cash"] = round(self.state["cash"] - dollar_amount, 2)
            self.state["ledger"].append({
                "timestamp": now_str,
                "type": "BUY",
                "ticker": ticker,
                "shares": round(added_shares, 6),
                "price": round(price, 4),
                "amount": round(dollar_amount, 2),
                "ex_date": None,
                "div_per_share": None,
                "realized_pnl": None,
            })
            self._append_history_point(self.state, event=f"BUY_{ticker}", timestamp=now_str)
            self.store.save_state(self.state)
            return True, (
                f"Bought {added_shares:.4f} shares of {ticker} @ ${price:.4f} "
                f"(${dollar_amount:,.2f}). Remaining Cash: ${self.state['cash']:,.2f}"
            )

    def sell_cef(self, ticker: str, quantity: float, by_shares: bool = False) -> Tuple[bool, str]:
        ticker = ticker.upper().strip()
        with self.lock:
            pos = self.state["positions"].get(ticker)
            if not pos or pos["shares"] <= 0:
                return False, f"You hold no shares of {ticker}."

            data = fetch_market_data([ticker]).get(ticker, {})
            price = data.get("price") or pos.get("last_price")
            if not price or price <= 0:
                return False, f"Could not retrieve a valid market price for {ticker}."

            if by_shares:
                sell_shares = quantity
                proceeds = sell_shares * price
            else:
                proceeds = quantity
                sell_shares = proceeds / price

            if sell_shares <= 0 or sell_shares > pos["shares"] + 1e-6:
                return False, f"Sell amount exceeds current holding ({pos['shares']:.4f} shares)."

            if abs(sell_shares - pos["shares"]) <= 1e-6:
                sell_shares = pos["shares"]
                proceeds = sell_shares * price
                pos["shares"] = 0.0
            else:
                pos["shares"] -= sell_shares

            now_str = utc_now_str()
            pos["last_price"] = price
            if data.get("ttm_div_per_share", 0.0) > 0:
                pos["ttm_div_per_share"] = data["ttm_div_per_share"]

            realized_pnl = (price - pos["avg_cost"]) * sell_shares
            self.state["cash"] = round(self.state["cash"] + proceeds, 2)
            self.state["ledger"].append({
                "timestamp": now_str,
                "type": "SELL",
                "ticker": ticker,
                "shares": round(sell_shares, 6),
                "price": round(price, 4),
                "amount": round(proceeds, 2),
                "ex_date": None,
                "div_per_share": None,
                "realized_pnl": round(realized_pnl, 2),
            })
            self._append_history_point(self.state, event=f"SELL_{ticker}", timestamp=now_str)
            self.store.save_state(self.state)
            return True, (
                f"Sold {sell_shares:.4f} shares of {ticker} @ ${price:.4f} "
                f"(${proceeds:,.2f} -> Cash | Realized P&L: ${realized_pnl:+,.2f})."
            )

    def get_snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return json.loads(json.dumps(self.state))


@st.cache_resource
def get_engine_and_worker(sync_on_startup: bool = True) -> CEFPortfolioEngine:
    store = GoogleSheetsStore()
    engine = CEFPortfolioEngine(store=store)

    if sync_on_startup and engine.restored_from_sheets:
        try:
            engine.refresh_prices_and_distributions()
        except Exception as exc:
            print(f"[Startup Sync Warn] {exc}")

    def _hourly_loop() -> None:
        while True:
            time.sleep(REFRESH_INTERVAL_SECONDS)
            try:
                engine.refresh_prices_and_distributions()
            except Exception as exc:
                print(f"[Hourly Worker Warn] {exc}")

    t = threading.Thread(target=_hourly_loop, daemon=True)
    t.start()
    return engine


if "startup_sync_enabled" not in st.session_state:
    st.session_state["startup_sync_enabled"] = True
if "drift_band_pct" not in st.session_state:
    st.session_state["drift_band_pct"] = DEFAULT_DRIFT_BAND_PCT
if "cash_deploy_threshold" not in st.session_state:
    st.session_state["cash_deploy_threshold"] = 250.0

try:
    engine = get_engine_and_worker(sync_on_startup=st.session_state["startup_sync_enabled"])
except Exception as exc:
    st.error(f"Google Sheets initialization error: {exc}")
    st.stop()

snapshot = engine.get_snapshot()
positions_dict = snapshot["positions"]
cash_balance = snapshot["cash"]
initial_capital = snapshot["initial_capital"]

# --- First Pass: Compute Portfolio Totals ---
total_cost_basis = 0.0
total_market_value = 0.0
total_unrealized = 0.0
total_distributions = 0.0
total_est_annual_income = 0.0

for ticker, pos in positions_dict.items():
    shares = pos["shares"]
    avg_cost = pos["avg_cost"]
    curr_price = pos.get("last_price") or avg_cost
    dists = pos.get("distributions_received", 0.0)
    ttm_div_ps = float(pos.get("ttm_div_per_share", 0.0))

    total_cost_basis += shares * avg_cost
    total_market_value += shares * curr_price
    total_unrealized += (shares * curr_price) - (shares * avg_cost)
    total_distributions += dists
    total_est_annual_income += shares * ttm_div_ps

total_equity = total_market_value + cash_balance
net_return_dol = total_equity - initial_capital
net_return_pct = (net_return_dol / initial_capital * 100.0) if initial_capital > 0 else 0.0

total_est_monthly_income = total_est_annual_income / 12.0
portfolio_invested_yield_pct = (
    (total_est_annual_income / total_market_value * 100.0) if total_market_value > 0 else 0.0
)

target_weight_pct = TARGET_WEIGHT * 100.0  # 5.00%
target_dollar_per_cef = total_equity * TARGET_WEIGHT
drift_band = float(st.session_state["drift_band_pct"])
cash_threshold = float(st.session_state["cash_deploy_threshold"])

# --- Second Pass: Build Holdings Rows ---
rows = []
overweight_alerts: List[Dict[str, Any]] = []
underweight_alerts: List[Dict[str, Any]] = []

for ticker in sorted(positions_dict.keys()):
    pos = positions_dict[ticker]
    shares = pos["shares"]
    avg_cost = pos["avg_cost"]
    curr_price = pos.get("last_price") or avg_cost
    dists = pos.get("distributions_received", 0.0)
    ttm_div_ps = float(pos.get("ttm_div_per_share", 0.0))

    cost_basis = shares * avg_cost
    mkt_val = shares * curr_price
    unrealized_dol = mkt_val - cost_basis
    unrealized_pct = (unrealized_dol / cost_basis * 100.0) if cost_basis > 0 else 0.0

    ttm_yield_pct = (ttm_div_ps / curr_price * 100.0) if curr_price > 0 else 0.0
    est_annual_inc = shares * ttm_div_ps
    est_monthly_inc = est_annual_inc / 12.0

    actual_weight_pct = (mkt_val / total_equity * 100.0) if total_equity > 0 else 0.0
    drift_pct = actual_weight_pct - target_weight_pct
    rebalance_delta_dol = target_dollar_per_cef - mkt_val

    if shares <= 0:
        status_badge = "⚪ Closed (0 sh)"
    elif drift_pct >= drift_band:
        status_badge = f"🔴 Overweight (+{drift_pct:.2f}%)"
        overweight_alerts.append({
            "ticker": ticker,
            "actual_pct": actual_weight_pct,
            "drift_pct": drift_pct,
            "trim_dol": abs(rebalance_delta_dol),
        })
    elif drift_pct <= -drift_band:
        if cash_balance >= min(cash_threshold, abs(rebalance_delta_dol)) and cash_balance > 0:
            status_badge = f"🟡 Underweight / Cash Ready ({drift_pct:.2f}%)"
        else:
            status_badge = f"🟠 Underweight ({drift_pct:.2f}%)"
        underweight_alerts.append({
            "ticker": ticker,
            "actual_pct": actual_weight_pct,
            "drift_pct": drift_pct,
            "need_dol": rebalance_delta_dol,
        })
    else:
        status_badge = "🟢 On Target (~5%)"

    rows.append({
        "Alert": status_badge,
        "Ticker": ticker,
        "Shares": round(shares, 4),
        "Purchase Price": round(avg_cost, 2),
        "Current Price": round(curr_price, 2),
        "Market Value": round(mkt_val, 2),
        "TTM Yield %": round(ttm_yield_pct, 2),
        "Est. Monthly Inc": round(est_monthly_inc, 2),
        "Est. Annual Inc": round(est_annual_inc, 2),
        "Actual Wt %": round(actual_weight_pct, 2),
        "Target Wt %": round(target_weight_pct, 2),
        "Drift %": round(drift_pct, 2),
        "To 5% Target ($)": round(rebalance_delta_dol, 2),
        "Unrealized $": round(unrealized_dol, 2),
        "Unrealized %": round(unrealized_pct, 2),
        "Distributions Earned": round(dists, 2),
    })

df_holdings = pd.DataFrame(rows)

# --- Screener State (Manual Refresh Only) ---
active_owned_tickers = sorted(t for t, p in positions_dict.items() if float(p.get("shares", 0.0)) > 0)
if "screener_df" not in st.session_state:
    st.session_state["screener_df"] = get_unowned_cef_candidates(
        owned_tickers=active_owned_tickers,
        limit=5,
        min_inception_year=2016,
        require_discount=True,
        min_securities=50,
        refresh_live_prices=False,
    )
    st.session_state["screener_last_updated"] = "Seed snapshot (click Refresh Screener for live prices)"

# --- Prepare Historical DataFrame ---
history_entries = snapshot.get("history", [])
df_history = pd.DataFrame(history_entries)
if not df_history.empty:
    df_history["dt"] = pd.to_datetime(df_history["timestamp"], errors="coerce")
    df_history = df_history.dropna(subset=["dt"]).sort_values("dt").reset_index(drop=True)

df_history_export = (
    df_history[["timestamp", "event", "total_value", "invested_value", "cash", "cumulative_distributions"]].rename(
        columns={
            "timestamp": "Timestamp",
            "event": "Trigger Event",
            "total_value": "Total Portfolio Value ($)",
            "invested_value": "Invested Market Value ($)",
            "cash": "Cash Balance ($)",
            "cumulative_distributions": "Cumulative Distributions ($)",
        }
    )
    if not df_history.empty
    else pd.DataFrame()
)

# --- Prepare Ledger & Distribution DataFrames ---
ledger_entries = snapshot.get("ledger", [])
df_ledger = pd.DataFrame(ledger_entries)
if not df_ledger.empty:
    df_ledger = df_ledger.iloc[::-1].reset_index(drop=True)
    df_dists_export = df_ledger[df_ledger["type"] == "DISTRIBUTION_TO_CASH"].copy()
    if not df_dists_export.empty:
        df_dists_export = df_dists_export[["timestamp", "ex_date", "ticker", "shares", "div_per_share", "amount"]].rename(
            columns={
                "timestamp": "Recorded At",
                "ex_date": "Ex-Dividend Date",
                "ticker": "CEF",
                "shares": "Shares Held",
                "div_per_share": "Payout / Share",
                "amount": "Cash Credited",
            }
        )
    df_ledger_export = df_ledger[["timestamp", "type", "ticker", "shares", "price", "amount", "ex_date", "realized_pnl"]].rename(
        columns={
            "timestamp": "Timestamp",
            "type": "Action",
            "ticker": "CEF",
            "shares": "Shares",
            "price": "Price",
            "amount": "Total ($)",
            "ex_date": "Ex-Div Date",
            "realized_pnl": "Realized P&L",
        }
    )
else:
    df_dists_export = pd.DataFrame()
    df_ledger_export = pd.DataFrame()

summary_meta = {
    "Exported At": utc_now_str(),
    "Last Refresh": snapshot.get("last_refresh", ""),
    "Initial Capital ($)": round(initial_capital, 2),
    "Total Portfolio Value ($)": round(total_equity, 2),
    "Cash Balance ($)": round(cash_balance, 2),
    "Invested Market Value ($)": round(total_market_value, 2),
    "Unrealized Gain / Loss ($)": round(total_unrealized, 2),
    "Cumulative Distributions ($)": round(total_distributions, 2),
    "Portfolio TTM Yield (%)": round(portfolio_invested_yield_pct, 2),
    "Projected Monthly Income ($)": round(total_est_monthly_income, 2),
    "Projected Annual Income ($)": round(total_est_annual_income, 2),
    "Net Return ($)": round(net_return_dol, 2),
    "Net Return (%)": round(net_return_pct, 2),
    "Target Weight (%)": round(target_weight_pct, 2),
    "Drift Alert Band (+/- %)": round(drift_band, 2),
}

export_stamp = datetime.now().strftime("%Y%m%d_%H%M")
df_screener = st.session_state["screener_df"]
csv_bytes = build_combined_csv_bytes(
    df_holdings, df_dists_export, df_ledger_export, df_history_export, summary_meta, df_screener
)
excel_engine = _detect_excel_engine()
excel_bytes = (
    build_excel_bytes(
        df_holdings, df_dists_export, df_ledger_export, df_history_export, summary_meta, excel_engine, df_screener
    )
    if excel_engine
    else None
)

# --- Header, Refresh & One-Click Export Bar ---
header_left, header_right = st.columns([2.2, 1.3])
with header_left:
    st.title("📈 CEF Virtual Income Portfolio")
    st.caption(
        "5.0% target weight per CEF • Google Sheets backend via gspread • "
        "Distributions sweep automatically into Cash"
    )
with header_right:
    st.write("")
    if st.button("🔄 Refresh Prices & Distributions", use_container_width=True, type="primary"):
        with st.spinner("Fetching latest prices/dividends and syncing Google Sheets..."):
            swept = engine.refresh_prices_and_distributions()
        if swept > 0:
            st.success(f"Updated! Swept ${swept:,.2f} in new distributions into Cash.")
        else:
            st.info("Prices updated and synced to Google Sheets. No new ex-dividend payouts.")

    exp_col1, exp_col2 = st.columns(2)
    with exp_col1:
        st.download_button(
            label="⬇️ Export CSV",
            data=csv_bytes,
            file_name=f"cef_portfolio_{export_stamp}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with exp_col2:
        if excel_bytes is not None:
            st.download_button(
                label="📊 Export Excel",
                data=excel_bytes,
                file_name=f"cef_portfolio_{export_stamp}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        else:
            st.button(
                "📊 Export Excel",
                disabled=True,
                help="Install openpyxl (`pip install openpyxl`) to enable .xlsx export.",
                use_container_width=True,
            )

st.caption(
    f"Synced with Google Sheet: **{engine.store.spreadsheet.title}** "
    f"(Created: {snapshot.get('created_at', 'N/A')} • Last saved: {snapshot.get('last_saved', 'N/A')})"
)

# --- Top KPI Strip ---
m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Total Portfolio Value", f"${total_equity:,.2f}", f"${net_return_dol:+,.2f} ({net_return_pct:+.2f}%)")
m2.metric("Cash Bucket", f"${cash_balance:,.2f}")
m3.metric("Invested Value", f"${total_market_value:,.2f}")
m4.metric("Unrealized P&L", f"${total_unrealized:+,.2f}")
m5.metric("Distributions Earned", f"${total_distributions:,.2f}")
m6.metric(
    "Est. Annual Income",
    f"${total_est_annual_income:,.2f}",
    f"${total_est_monthly_income:,.2f}/mo • {portfolio_invested_yield_pct:.2f}% TTM",
)

# --- Dynamic Rebalance & Cash Deployment Alert Banner ---
alert_msgs: List[str] = []
if cash_balance >= cash_threshold:
    if underweight_alerts:
        most_underweight = sorted(underweight_alerts, key=lambda x: x["drift_pct"])[0]
        suggested_amt = min(cash_balance, round(most_underweight["need_dol"], 2))
        alert_msgs.append(
            f"**Cash Ready to Deploy (${cash_balance:,.2f}):** Accumulated distributions/cash exceed your "
            f"${cash_threshold:,.0f} threshold. Top underweight candidate is **{most_underweight['ticker']}** "
            f"({most_underweight['actual_pct']:.2f}% vs 5.00% target; add **~${suggested_amt:,.2f}**)."
        )
    else:
        alert_msgs.append(
            f"**Cash Ready to Deploy (${cash_balance:,.2f}):** Cash exceeds your ${cash_threshold:,.0f} deployment "
            f"threshold and all active CEFs are within ±{drift_band:.2f}% of target."
        )

if overweight_alerts:
    ow_list = ", ".join(
        f"{x['ticker']} ({x['actual_pct']:.2f}%, trim ~${x['trim_dol']:,.0f})"
        for x in sorted(overweight_alerts, key=lambda x: x["drift_pct"], reverse=True)
    )
    alert_msgs.append(f"**Overweight Drift (> +{drift_band:.2f}%):** {ow_list}")

if underweight_alerts:
    uw_list = ", ".join(
        f"{x['ticker']} ({x['actual_pct']:.2f}%, add ~${x['need_dol']:,.0f})"
        for x in sorted(underweight_alerts, key=lambda x: x["drift_pct"])
    )
    alert_msgs.append(f"**Underweight Drift (< -{drift_band:.2f}%):** {uw_list}")

if alert_msgs:
    st.warning(" • ".join(alert_msgs), icon="⚠️")
else:
    st.success(
        f"All positions are within ±{drift_band:.2f}% of the 5.00% target weight, and Cash (${cash_balance:,.2f}) "
        f"is below your ${cash_threshold:,.0f} deployment threshold.",
        icon="✅",
    )

st.caption(
    f"Last refreshed: **{snapshot['last_refresh']}** (auto-refreshes every 60 minutes while running) • "
    "TTM Yield and projected monthly/annual income are based on trailing 12-month distributions per share."
)
st.divider()

# --- Historical Total Value & Cash Balance Chart Section ---
chart_hdr_col, range_col = st.columns([2.2, 1.3])
with chart_hdr_col:
    st.subheader("Portfolio Value & Cash Bucket History")
with range_col:
    time_window = st.radio(
        "Time Window",
        ["24H", "7D", "30D", "All"],
        index=3,
        horizontal=True,
        label_visibility="collapsed",
    )

if not df_history.empty:
    df_plot = df_history.copy()
    now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
    if time_window == "24H":
        df_plot = df_plot[df_plot["dt"] >= now_utc - pd.Timedelta(hours=24)]
    elif time_window == "7D":
        df_plot = df_plot[df_plot["dt"] >= now_utc - pd.Timedelta(days=7)]
    elif time_window == "30D":
        df_plot = df_plot[df_plot["dt"] >= now_utc - pd.Timedelta(days=30)]

    if df_plot.empty:
        df_plot = df_history.tail(20).copy()

    df_plot["Time"] = df_plot["dt"].dt.strftime("%Y-%m-%d %H:%M")

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        st.markdown("**Total Portfolio Value vs. Invested Value ($)**")
        chart_val_df = df_plot.set_index("Time")[["total_value", "invested_value"]].rename(
            columns={
                "total_value": "Total Portfolio Value ($)",
                "invested_value": "Invested Market Value ($)",
            }
        )
        st.line_chart(chart_val_df, height=270, color=["#2563eb", "#16a34a"])

    with c_right:
        st.markdown("**Cash Bucket & Cumulative Distributions ($)**")
        chart_cash_df = df_plot.set_index("Time")[["cash", "cumulative_distributions"]].rename(
            columns={
                "cash": "Cash Bucket ($)",
                "cumulative_distributions": "Cumulative Distributions ($)",
            }
        )
        st.area_chart(chart_cash_df, height=270, color=["#f59e0b", "#0ea5e9"])

    with st.expander("📋 View Historical Snapshot Log"):
        st.dataframe(
            df_history_export.iloc[::-1].style.format({
                "Total Portfolio Value ($)": "${:,.2f}",
                "Invested Market Value ($)": "${:,.2f}",
                "Cash Balance ($)": "${:,.2f}",
                "Cumulative Distributions ($)": "${:,.2f}",
            }),
            use_container_width=True,
            hide_index=True,
            height=220,
        )
else:
    st.info("Historical snapshots will populate automatically as hourly refreshes and trades occur.")

st.divider()

# --- Main Layout: Holdings Table (Left) & Cash Allocation Controls (Right) ---
col_holdings, col_controls = st.columns([2.45, 1.0], gap="large")

with col_holdings:
    hdr_col, filter_col = st.columns([2, 1])
    with hdr_col:
        st.subheader("Holdings, Yield Projections & Drift Alerts")
    with filter_col:
        show_only_alerts = st.checkbox("Show drifted positions only", value=False)

    if not df_holdings.empty:
        df_view = df_holdings.copy()
        if show_only_alerts:
            df_view = df_view[df_view["Drift %"].abs() >= drift_band]

        def _color_pnl(val: float) -> str:
            if val > 0:
                return "color: #16a34a; font-weight: 600;"
            if val < 0:
                return "color: #dc2626; font-weight: 600;"
            return ""

        def _color_drift(val: float) -> str:
            if val >= drift_band:
                return "color: #dc2626; font-weight: 600;"
            if val <= -drift_band:
                return "color: #d97706; font-weight: 600;"
            return "color: #16a34a;"

        if df_view.empty:
            st.info(f"No holdings have drifted outside ±{drift_band:.2f}% of the 5.00% target.")
        else:
            styled_df = (
                df_view.style
                .format({
                    "Shares": "{:,.4f}",
                    "Purchase Price": "${:,.2f}",
                    "Current Price": "${:,.2f}",
                    "Market Value": "${:,.2f}",
                    "TTM Yield %": "{:.2f}%",
                    "Est. Monthly Inc": "${:,.2f}",
                    "Est. Annual Inc": "${:,.2f}",
                    "Actual Wt %": "{:.2f}%",
                    "Target Wt %": "{:.2f}%",
                    "Drift %": "{:+.2f}%",
                    "To 5% Target ($)": "${:+,.2f}",
                    "Unrealized $": "${:+,.2f}",
                    "Unrealized %": "{:+.2f}%",
                    "Distributions Earned": "${:,.2f}",
                })
                .map(_color_pnl, subset=["Unrealized $", "Unrealized %"])
                .map(_color_drift, subset=["Drift %"])
            )
            st.dataframe(styled_df, use_container_width=True, hide_index=True, height=560)
    else:
        st.info("No CEF positions currently held.")

with col_controls:
    st.subheader("Cash Allocation Controls")
    tab_buy, tab_sell = st.tabs(["🟢 Buy CEF", "🔴 Sell CEF"])

    with tab_buy:
        st.write(f"Available Cash: **${cash_balance:,.2f}**")
        existing_tickers = sorted(positions_dict.keys())
        buy_mode = st.radio(
            "Target Fund",
            ["Existing Position", "New CEF Ticker"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if buy_mode == "Existing Position" and existing_tickers:
            default_idx = 0
            if underweight_alerts:
                top_uw_ticker = sorted(underweight_alerts, key=lambda x: x["drift_pct"])[0]["ticker"]
                if top_uw_ticker in existing_tickers:
                    default_idx = existing_tickers.index(top_uw_ticker)
            buy_ticker = st.selectbox("Select CEF", existing_tickers, index=default_idx, key="buy_select")
        else:
            buy_ticker = st.text_input("Enter CEF Ticker (e.g., GOF, BBF)", key="buy_text").upper().strip()

        max_buy = float(cash_balance) if cash_balance > 0 else 0.0
        default_buy = min(round(initial_capital * TARGET_WEIGHT, 2), max_buy)

        preset_col1, preset_col2, preset_col3 = st.columns(3)
        if preset_col1.button("25% Cash", use_container_width=True, disabled=max_buy <= 0):
            st.session_state["buy_usd_input"] = round(max_buy * 0.25, 2)
        if preset_col2.button("50% Cash", use_container_width=True, disabled=max_buy <= 0):
            st.session_state["buy_usd_input"] = round(max_buy * 0.50, 2)
        if preset_col3.button("100% Cash", use_container_width=True, disabled=max_buy <= 0):
            st.session_state["buy_usd_input"] = round(max_buy, 2)

        buy_amount = st.number_input(
            "Dollar Amount to Invest ($)",
            min_value=0.0,
            max_value=max(max_buy, 0.01),
            value=st.session_state.get("buy_usd_input", default_buy),
            step=100.0,
            format="%.2f",
        )

        if st.button("Execute Buy Order", use_container_width=True, type="primary", disabled=max_buy <= 0):
            ok, msg = engine.buy_cef(buy_ticker, buy_amount)
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

    with tab_sell:
        active_positions = [t for t, p in sorted(positions_dict.items()) if p["shares"] > 0]
        if not active_positions:
            st.info("No active shares available to sell.")
        else:
            default_sell_idx = 0
            if overweight_alerts:
                top_ow_ticker = sorted(overweight_alerts, key=lambda x: x["drift_pct"], reverse=True)[0]["ticker"]
                if top_ow_ticker in active_positions:
                    default_sell_idx = active_positions.index(top_ow_ticker)

            sell_ticker = st.selectbox("Select CEF to Sell", active_positions, index=default_sell_idx, key="sell_select")
            pos_info = positions_dict[sell_ticker]
            curr_px = pos_info.get("last_price") or pos_info["avg_cost"]
            est_val = pos_info["shares"] * curr_px
            st.caption(
                f"Holding: **{pos_info['shares']:.4f} sh** @ ~${curr_px:.2f} "
                f"(Est. Value: **${est_val:,.2f}**)"
            )

            sell_unit = st.radio("Sell By", ["Dollars ($)", "Shares", "Sell 100%"], horizontal=True)
            if sell_unit == "Sell 100%":
                sell_qty = pos_info["shares"]
                by_shares_flag = True
                st.write(f"Liquidating all **{sell_qty:.4f} shares** (~${est_val:,.2f} -> Cash)")
            elif sell_unit == "Dollars ($)":
                sell_qty = st.number_input(
                    "Dollar Amount to Sell ($)",
                    min_value=0.01,
                    max_value=float(round(est_val, 2)),
                    value=min(1000.0, float(round(est_val, 2))),
                    step=100.0,
                    format="%.2f",
                )
                by_shares_flag = False
            else:
                sell_qty = st.number_input(
                    "Shares to Sell",
                    min_value=0.0001,
                    max_value=float(pos_info["shares"]),
                    value=float(pos_info["shares"]),
                    step=1.0,
                    format="%.4f",
                )
                by_shares_flag = True

            if st.button("Execute Sell Order -> Cash", use_container_width=True):
                ok, msg = engine.sell_cef(sell_ticker, sell_qty, by_shares=by_shares_flag)
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    with st.expander("🎯 Alert Thresholds & Sheet Controls"):
        st.session_state["drift_band_pct"] = st.number_input(
            "Weight Drift Alert Band (± % from 5.0%)",
            min_value=0.10,
            max_value=10.0,
            value=float(st.session_state["drift_band_pct"]),
            step=0.25,
            format="%.2f",
        )
        st.session_state["cash_deploy_threshold"] = st.number_input(
            "Cash Ready-to-Deploy Alert Threshold ($)",
            min_value=10.0,
            max_value=100_000.0,
            value=float(st.session_state["cash_deploy_threshold"]),
            step=50.0,
            format="%.2f",
        )
        st.session_state["startup_sync_enabled"] = st.checkbox(
            "Sync prices & distributions automatically on startup",
            value=st.session_state["startup_sync_enabled"],
        )
        if st.button("Sync to Google Sheets Now", use_container_width=True):
            engine.force_save()
            st.success("Synced current state to Google Sheets.")

        st.divider()
        new_cap = st.number_input(
            "Initial Virtual Capital ($)",
            min_value=5_000.0,
            max_value=10_000_000.0,
            value=float(initial_capital),
            step=5_000.0,
        )
        custom_list_str = st.text_area(
            "Initial 20-CEF Universe (~5% each)",
            value=", ".join(DEFAULT_CEF_UNIVERSE),
            height=90,
        )
        if st.button("Reset & Re-Initialize 5% Allocations", use_container_width=True):
            parsed_tickers = [t.strip().upper() for t in custom_list_str.split(",") if t.strip()]
            with st.spinner("Initializing new 5% equal-weight CEF portfolio in Google Sheets..."):
                engine.reset_portfolio(new_cap, parsed_tickers)
            st.success("Portfolio reset in Google Sheets!")
            st.rerun()

st.divider()

# --- Manual-Refresh 5 Unowned CEF Candidates Screener ---
scr_hdr_col, scr_btn_col = st.columns([3.5, 1.0])
with scr_hdr_col:
    st.subheader("🔎 5 Unowned CEF Candidates (Manual Refresh)")
    st.caption(f"Last updated: **{st.session_state['screener_last_updated']}**")
with scr_btn_col:
    st.write("")
    if st.button("Refresh Screener", use_container_width=True):
        with st.spinner("Fetching live prices & TTM yields for unowned CEFs..."):
            st.session_state["screener_df"] = get_unowned_cef_candidates(
                owned_tickers=active_owned_tickers,
                limit=5,
                min_inception_year=2016,
                require_discount=True,
                min_securities=50,
                refresh_live_prices=True,
            )
            st.session_state["screener_last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.rerun()

df_screener = st.session_state["screener_df"]
if df_screener is not None and not df_screener.empty:
    st.dataframe(
        df_screener.style.format({
            "TTM Yield %": "{:.2f}%",
            "Distribution Rate": "{:.2f}%",
            "Current Price": "${:.2f}",
            "Discount to NAV": "{:+.2f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("No unowned CEF candidates matched the current filters.")

st.divider()

# --- Bottom Section: Distribution History & Transaction Ledger ---
st.subheader("Distribution History & Cash Ledger")

if not df_ledger.empty:
    tab_dists, tab_all = st.tabs(["💵 Distribution History (Swept to Cash)", "📜 Full Transaction Ledger"])

    with tab_dists:
        if df_dists_export.empty:
            st.info(
                "No distributions have crossed an ex-dividend date since your portfolio was initialized. "
                "When any held CEF goes ex-dividend, its payout will appear here and credit directly to Cash."
            )
        else:
            st.dataframe(
                df_dists_export.style.format({
                    "Shares Held": "{:,.4f}",
                    "Payout / Share": "${:,.4f}",
                    "Cash Credited": "${:,.2f}",
                }),
                use_container_width=True,
                hide_index=True,
            )

    with tab_all:
        st.dataframe(
            df_ledger_export.style.format({
                "Shares": "{:,.4f}",
                "Price": "${:,.2f}",
                "Total ($)": "${:,.2f}",
                "Realized P&L": lambda x: f"${x:+,.2f}" if pd.notnull(x) else "—",
            }),
            use_container_width=True,
            hide_index=True,
        )
else:
    st.info("No ledger activity recorded yet.")
