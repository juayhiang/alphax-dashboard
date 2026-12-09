"""
AlphaX Paper Trade Dashboard
Displays live P&L, equity curves, drawdown and trade logs for:
  AEARN-MOMO-001, CNP-DKPL-V2, ODFL-NETPREM-001,
  NOPE-EOD-001, EARN-B03-001, EPS-BCDC-001,
  FSCORE-001, HURST-001, INST-ACT-AVGDOWN-001,
  SPY-NOLOSS-BUTTERFLY, SPY-NOLOSS-IRON-CONDOR
"""

import os
import io
import time
import pandas as pd
import numpy as np
import requests
from datetime import datetime
from zoneinfo import ZoneInfo
import dash
from dash import dcc, html, dash_table, Input, Output
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from ibkr_costs import apply_ibkr_costs

# ── CONFIG ────────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
LIVE_MARKS_FILE = os.path.join(DATA_DIR, 'live_marks.csv')

# Data CSVs are fetched straight from GitHub on every refresh instead of read
# off local disk. Render only refreshes local disk on a full rebuild+deploy,
# but data-only commits land every ~15 min (sync_live_marks.py, each bot's
# own sync_to_dashboard() call) -- redeploying on every single one isn't
# viable, so local disk silently drifted hours behind GitHub. Confirmed real
# 2026-08-13: site showed an INST-ACT-AVGDOWN-001/UPS position as 'open'
# ~8 hours after the bot had already closed it and pushed the close, because
# no rebuild had happened in between.
#
# Uses api.github.com's Contents endpoint, NOT raw.githubusercontent.com.
# raw.githubusercontent.com sits behind a Varnish CDN with a hard 5-minute
# cache that IGNORES query strings when computing its cache key -- confirmed
# real 2026-08-13 by inspecting response headers directly: a request with a
# unique cache-busting `?_=<timestamp>` param still came back `X-Cache: HIT`,
# identical to a request with no param at all. That "fix" was silently doing
# nothing the whole time. api.github.com's Contents API caches for only 60s
# (`Cache-Control: max-age=60`, confirmed via the same header check) and,
# critically, actually reflects a fresh push when raw.githubusercontent.com
# was still serving 5-minute-old content in the same test. Unauthenticated
# rate limit is 60 req/hour -- fine for one person checking in, but add a
# GITHUB_TOKEN env var in Render (Settings -> Environment) for 5000/hour if
# this ever needs to support continuous multi-viewer polling.
GITHUB_API_BASE = 'https://api.github.com/repos/juayhiang/alphax-dashboard/contents/data'
GITHUB_RAW_BASE = 'https://raw.githubusercontent.com/juayhiang/alphax-dashboard/main/data'
GITHUB_TOKEN = os.environ.get('GITHUB_TOKEN')


# Per-file GitHub-fetch outcome, surfaced on the page itself (via the
# fetch-status marker below) since Render server logs aren't reachable from
# here to debug a silent fallback -- e.g. a stale negative-cache entry on
# whichever GitHub raw CDN edge Render's servers hit, which wouldn't show up
# testing from a different machine/edge. Keyed by filename (not a single
# overwritten last-result) -- a single shared "last" value previously masked
# an earlier file's failure whenever a later file in the same loop happened
# to succeed.
_fetch_status_by_file = {}

# In-process cache shared across every visitor's request (module-level, one
# gunicorn worker serving everyone) -- filename -> (fetched_at_monotonic, text).
# Without this, EVERY page load/auto-refresh from EVERY visitor re-ran the
# full 3-tier fetch below for all 12 files, so total request volume scaled
# with traffic instead of with time. Confirmed real 2026-08-17: that volume
# alone was enough to exhaust both the api.github.com tier AND (new that
# day) get raw.githubusercontent.com itself returning 429s, and the combined
# fallback latency across 12 files blew past gunicorn's 30s worker timeout,
# 500ing the whole page for every visitor. Capping real fetches to once per
# file per TTL, regardless of how many people are looking at the page at
# once, fixes the volume at its source instead of trying to survive it.
_CACHE_TTL_SECONDS = 60
_csv_cache: dict = {}


def _preview(filename, text):
    if filename != 'live_marks.csv' or not text:
        return ''
    lines = text.splitlines()
    return f' | row1={lines[1][:70] if len(lines) > 1 else "(no data rows)"}'


def _fetch_csv_text(filename):
    """Cache-fronted entry point -- see _fetch_csv_text_uncached for the real fetch."""
    cached = _csv_cache.get(filename)
    if cached is not None:
        fetched_at, text = cached
        if time.monotonic() - fetched_at < _CACHE_TTL_SECONDS:
            return text

    text = _fetch_csv_text_uncached(filename)
    _csv_cache[filename] = (time.monotonic(), text)
    return text


def _fetch_csv_text_uncached(filename):
    """
    Three-tier fetch, each tier a safety net for the one before it -- no
    single failure mode should ever regress below the WORST tier's bound:

      1. api.github.com Contents API -- freshest (60s cache), but
         unauthenticated calls are capped at 60 req/hour SHARED across
         every visitor hitting Render's server IP. Confirmed real
         2026-08-13: this session's own testing alone exhausted the quota
         within about an hour, and every fetch started 403'ing at once.
      2. raw.githubusercontent.com -- slower (hard 5-min cache, confirmed
         via X-Cache: HIT even with cache-busting query params, so treat
         it as a flat 5-min-stale-worst-case source, nothing more), but
         NOT rate-limited the same way, so it's a reliable fallback for
         exactly the failure mode in (1).
      3. Local disk (baked in at last deploy) -- last resort if GitHub is
         unreachable entirely.

    Add a GITHUB_TOKEN env var in Render (Settings -> Environment) to raise
    (1)'s limit to 5000/hour, at which point tier 2 should stop triggering
    in practice.
    """
    api_headers = {
        'Accept': 'application/vnd.github.raw+json',
        'X-GitHub-Api-Version': '2022-11-28',
    }
    if GITHUB_TOKEN:
        api_headers['Authorization'] = f'Bearer {GITHUB_TOKEN}'

    try:
        resp = requests.get(f'{GITHUB_API_BASE}/{filename}', timeout=5, headers=api_headers)
        resp.raise_for_status()
        remaining = resp.headers.get('X-RateLimit-Remaining', '?')
        _fetch_status_by_file[filename] = (
            f'OK via api (HTTP {resp.status_code}, {remaining} req left this hour)'
            f'{_preview(filename, resp.text)}'
        )
        return resp.text
    except Exception as e_api:
        # Python 3 deletes exception-clause variables when the clause exits,
        # so e_api itself can't be referenced past this block -- capture the
        # message as a plain string now for the combined-failure report below.
        api_err = f'{type(e_api).__name__}: {e_api}'
        print(f'[data] api.github.com fetch failed for {filename} ({api_err}) -- trying raw fallback.')

    try:
        resp = requests.get(f'{GITHUB_RAW_BASE}/{filename}', timeout=5)
        resp.raise_for_status()
        _fetch_status_by_file[filename] = (
            f'OK via raw-fallback (HTTP {resp.status_code}, up to 5min stale)'
            f'{_preview(filename, resp.text)}'
        )
        return resp.text
    except Exception as e_raw:
        _fetch_status_by_file[filename] = f'FAILED both api+raw (api: {api_err}; raw: {type(e_raw).__name__}: {e_raw})'
        print(f'[data] raw.githubusercontent.com fetch also failed for {filename} ({e_raw}) -- falling back to local copy.')
        local_path = os.path.join(DATA_DIR, filename)
        if os.path.exists(local_path):
            with open(local_path, encoding='utf-8') as f:
                return f.read()
        return None

STRATEGIES = {
    'AEARN-MOMO-001'  : {'file': 'aearn_trades.csv',   'color': '#2ecc71', 'capital': 10000},
    # 'CNP-DKPL-V2'   : paused + removed from the portfolio 2026-10-01 (no edge; Strategy_Submissions/10_CNP_ODFL)
    # 'ODFL-NETPREM-001': paused + removed from the portfolio 2026-10-01 (no edge + data bug; see above)
    'NOPE-EOD-001'    : {'file': 'nope_trades.csv',    'color': '#a855f7', 'capital': 10000},
    'EARN-B03-001'    : {'file': 'earn_trades.csv',    'color': '#f59e0b', 'capital': 10000},
    'EPS-BCDC-001'    : {'file': 'eps_trades.csv',     'color': '#06b6d4', 'capital': 10000},
    'FSCORE-001'      : {'file': 'fscore_trades.csv',  'color': '#ec4899', 'capital':  8200},   # per trade; 10,000 until 15 Oct 2026
    'HURST-001'            : {'file': 'hurst_trades.csv',        'color': '#84cc16', 'capital': 12000},   # per trade; 10,000 until 15 Oct 2026
    'INST-ACT-AVGDOWN-001' : {'file': 'inst_avgdown_trades.csv', 'color': '#f97316', 'capital': 16000},   # per trade; 5,000 until 15 Oct 2026
    'SPY-NOLOSS-BUTTERFLY'   : {'file': 'spy_butterfly_trades.csv',     'color': '#22d3ee', 'capital': 10000, 'net': True},
    'SPY-NOLOSS-IRON-CONDOR' : {'file': 'spy_iron_condor_trades.csv',   'color': '#eab308', 'capital': 10000, 'net': True},
    # Market-neutral lane (Sep-Oct 2026 challenge): one row per leg / per position-month
    'VMA-PAIRS-001'          : {'file': 'vma_trades.csv',               'color': '#14b8a6', 'capital': 10000, 'net': True},
    'MOM-SP100-001'          : {'file': 'mom_trades.csv',               'color': '#8b5cf6', 'capital': 50000, 'net': True},
    'DTC-SP500-001'          : {'file': 'dtc_trades.csv',               'color': '#f97316', 'capital': 50000, 'net': True},
    'NSI-SP500-001'          : {'file': 'nsi_trades.csv',               'color': '#06b6d4', 'capital': 250000, 'net': True},
    'VMA-PAIRS-HOURLY'       : {'file': 'vma_hourly_trades.csv',        'color': '#f472b6', 'capital': 10000, 'net': True},
    'VMA-H-FUNCTEST-Z05'     : {'file': 'vma_hourly_functest_trades.csv', 'color': '#fb923c', 'capital': 10000, 'net': True},
    'MOM-FUNCTEST-WEEKLY'    : {'file': 'mom_functest_trades.csv',      'color': '#a3e635', 'capital': 50000, 'net': True},
    'MOM-FUNCTEST-1MIN'      : {'file': 'mom_1min_functest_trades.csv', 'color': '#facc15', 'capital': 50000, 'net': True},
    'DTC-FUNCTEST-1MIN'      : {'file': 'dtc_1min_functest_trades.csv', 'color': '#fbbf24', 'capital': 50000, 'net': True},
    'NSI-FUNCTEST-1MIN'      : {'file': 'nsi_1min_functest_trades.csv', 'color': '#67e8f9', 'capital': 250000, 'net': True},
    'OSR-SP500-001'          : {'file': 'osr_trades.csv',               'color': '#a855f7', 'capital': 250000, 'net': True},
    'OSR-FUNCTEST-1MIN'      : {'file': 'osr_1min_functest_trades.csv', 'color': '#d8b4fe', 'capital': 100000, 'net': True},
    'VMA-FUNCTEST-1MIN'      : {'file': 'vma_1min_functest_trades.csv', 'color': '#fb7185', 'capital': 10000, 'net': True},
    'NSI-MID-001'            : {'file': 'nsi_mid_trades.csv',            'color': '#5eead4', 'capital': 150000, 'net': True},
    'MOM-SP100-V2'           : {'file': 'mom_v2_trades.csv',             'color': '#c4b5fd', 'capital': 50000, 'net': True},
    'MOM-V2-FUNCTEST-1MIN'   : {'file': 'mom_v2_1min_functest_trades.csv', 'color': '#a78bfa', 'capital': 50000, 'net': True},
    'NSI-MID-FUNCTEST-1MIN'  : {'file': 'nsi_mid_1min_functest_trades.csv', 'color': '#2dd4bf', 'capital': 50000, 'net': True},
    # Nov 2026 round: GEX-gated QQQ/IWM weekly put spreads (submission GEXPUT-QQQ-IWM); one row per spread, P&L net of IBKR commissions
    'GEXPUT-001'             : {'file': 'gexput_trades.csv',             'color': '#38bdf8', 'capital': 10000, 'net': True},
    # Nov 2026 round: long new spin-offs / short IWM, 6-month hold (submission SPINOFF-IWM); one row per leg, P&L net of IBKR commissions
    'SPINOFF-001'            : {'file': 'spinoff_trades.csv',            'color': '#f472b6', 'capital': 100000, 'net': True},
    # 2026-11-03 functional test of SPINOFF-IWM (spin-offs vs VTWO, opened 10:00 ET, closed 15:50 ET); one row per leg
    'SPINOFF-FUNCTEST-1DAY'  : {'file': 'spinoff_functest_trades.csv',   'color': '#f9a8d4', 'capital': 30000,  'net': True},
    # 2026-11-04 functional test of GEXPUT-QQQ-IWM (no gate, sold 13:00 ET, bought back 14:30 ET); one row per spread
    'GEXPUT-FUNCTEST-1DAY'   : {'file': 'gexput_functest_trades.csv',    'color': '#7dd3fc', 'capital': 10000,  'net': True},
    # Nov 2026 round: long 100 TLT over the last 3 sessions of each month (submission MONTHEND-TLT); first rule trade 24-30 Nov 2026
    'MONTHEND-TLT-001'       : {'file': 'monthend_tlt_trades.csv',       'color': '#fde047', 'capital': 10000,  'net': True},
    # 2026-11-04 functional test of MONTHEND-TLT (100 TLT bought 10:00 ET, sold 15:50 ET the same day; not the rule timing)
    'MONTHEND-TLT-FUNCTEST-1DAY': {'file': 'monthend_tlt_functest_trades.csv', 'color': '#fef08a', 'capital': 10000, 'net': True},
    'DESPAC-001'             : {'file': 'despac_trades.csv',             'color': '#fb923c', 'capital': 100000, 'net': True},
    'DESPAC-FUNCTEST-1DAY'   : {'file': 'despac_functest_trades.csv',    'color': '#fdba74', 'capital': 20000,  'net': True},
}

# Strategy bundles: a submitted strategy made of several bots (no bot of its own). Display only -- a bundle card sums its
# sleeves' trades, capital and unrealized P&L. Not part of STRATEGIES, so the PORTFOLIO COMBINED card never double counts.
BUNDLES = {
    'DTC+OSR PORTFOLIO (Strategy 6)'      : {'parts': ['DTC-SP500-001', 'OSR-SP500-001'],         'color': '#c084fc'},
    'DTC+OSR PORTFOLIO 1-MIN (Form 6 p.4)': {'parts': ['DTC-FUNCTEST-1MIN', 'OSR-FUNCTEST-1MIN'], 'color': '#e9d5ff'},
    # 2026-10-22: Form 9 / trial #109 MN3 = OSR + NSI-MID + DTC (live paper books USD 250k + 150k + 50k; backtest 3 x 250k)
    'MN3 PORTFOLIO OSR+NSI-MID+DTC (Form 9)'      : {'parts': ['OSR-SP500-001', 'NSI-MID-001', 'DTC-SP500-001'], 'color': '#f0abfc'},
    'MN3 PORTFOLIO 1-MIN (Form 9 p.4)'            : {'parts': ['OSR-FUNCTEST-1MIN', 'NSI-MID-FUNCTEST-1MIN', 'DTC-FUNCTEST-1MIN'], 'color': '#fae8ff'},
}

# 'net': True = the bot's own dollar_pnl already has IBKR's actual commissions taken off (fill commissionReport).
# Every other strategy is converted to net P&L at load time by ibkr_costs.apply_ibkr_costs().

# 2026-10-22: retired / functional-test bots -- still listed and in the trade log, hidden by default on the two charts.
RETIRED = {'MOM-SP100-001', 'VMA-PAIRS-HOURLY',
           # 2026-12-09 (user): Nov-round bots + EARN/AEARN/NOPE retired; SPINOFF/DESPAC closed out 9 Dec
           'GEXPUT-001', 'SPINOFF-001', 'DESPAC-001', 'EARN-B03-001', 'AEARN-MOMO-001', 'NOPE-EOD-001'}


def _is_retired(name):
    return 'FUNCTEST' in name or name in RETIRED


# Columns to show in trade table per strategy (extra signal columns)
EXTRA_COLS = {
    'NOPE-EOD-001' : ['z_score', 'eod_nope'],
    'EARN-B03-001' : ['reaction_pct', 'expected_pct', 'source'],
    'EPS-BCDC-001' : ['score'],
    'FSCORE-001'   : ['score'],
    'HURST-001'            : ['hurst', 'regime'],
    'INST-ACT-AVGDOWN-001' : ['discount_pct', 'institution'],
    'VMA-PAIRS-001'        : ['z_score', 'hedge_beta', 'exit_reason'],
    'MOM-SP100-001'        : ['role', 'score', 'beta', 'month'],
    'DTC-SP500-001'        : ['role', 'score', 'beta', 'month'],
    'NSI-SP500-001'        : ['role', 'score', 'beta', 'month'],
    'VMA-PAIRS-HOURLY'     : ['z_score', 'hedge_beta', 'exit_reason'],
    'VMA-H-FUNCTEST-Z05'   : ['z_score', 'hedge_beta', 'exit_reason'],
    'MOM-FUNCTEST-WEEKLY'  : ['role', 'score', 'beta', 'month'],
    'MOM-FUNCTEST-1MIN'    : ['role', 'score', 'beta', 'commission'],
    'DTC-FUNCTEST-1MIN'    : ['role', 'score', 'beta', 'commission'],
    'NSI-FUNCTEST-1MIN'    : ['role', 'score', 'beta', 'commission'],
    'OSR-SP500-001'        : ['role', 'score', 'beta', 'month'],
    'OSR-FUNCTEST-1MIN'    : ['role', 'score', 'beta', 'commission'],
    'NSI-MID-FUNCTEST-1MIN': ['role', 'score', 'beta', 'commission'],
    'MOM-V2-FUNCTEST-1MIN' : ['role', 'score', 'beta', 'commission'],
    'VMA-FUNCTEST-1MIN'    : ['z_score', 'hedge_beta', 'exit_reason'],
    'GEXPUT-001'           : ['expiry', 'K_short', 'K_long', 'spx_gex', 'exit_reason'],
    'SPINOFF-001'          : ['role', 'pair_id', 'planned_exit', 'catch_up'],
    'DESPAC-001'           : ['role', 'pair_id', 'planned_exit', 'catch_up'],
    'SPINOFF-FUNCTEST-1DAY': ['role', 'pair_id', 'entry_time', 'exit_time'],
}

# ── HELPERS ───────────────────────────────────────────────────────────────────
def load_trades(csv_text, net=False):
    """
    Parse a trade CSV (already-fetched text, see _fetch_csv_text) safely.
    net=False: closed-trade dollar_pnl is converted to NET of IBKR commissions/fees (ibkr_costs.py).
    Normalises column names across all 5 strategies:
      - entry_date / date  → date
      - ticker / symbol    → symbol
      - NOPE trades have no direction → filled as LONG
    """
    if not csv_text:
        return pd.DataFrame()
    try:
        df = pd.read_csv(io.StringIO(csv_text))
        if df.empty:
            return pd.DataFrame()

        # Normalise date column
        if 'entry_date' in df.columns and 'date' not in df.columns:
            df = df.rename(columns={'entry_date': 'date'})
        # format='mixed': entry_date shows up as both bare "YYYY-MM-DD" and
        # "YYYY-MM-DD HH:MM:SS" across rows in the same file. Without this,
        # pandas infers one format from the first rows and silently NaTs
        # (then drops) any row that doesn't match it -- confirmed real,
        # 2026-08-01: a closed NOPE-EOD-001/AMD trade vanished from the
        # dashboard entirely because its entry_date lacked the " 00:00:00"
        # suffix that earlier rows in the file happened to have.
        df['date'] = pd.to_datetime(df['date'], errors='coerce', format='mixed')
        df = df.dropna(subset=['date']).sort_values('date').reset_index(drop=True)

        # Normalise ticker / symbol
        if 'ticker' in df.columns and 'symbol' not in df.columns:
            df = df.rename(columns={'ticker': 'symbol'})

        # NOPE is always LONG — add direction if missing
        if 'direction' not in df.columns:
            df['direction'] = 'LONG'
        else:   # long-only bots gained the column 2026-09-29; rows they write later may leave it blank
            df['direction'] = df['direction'].fillna('LONG').replace('', 'LONG')

        if not net:
            df = apply_ibkr_costs(df)
        return df
    except Exception:
        return pd.DataFrame()


def compute_stats(df, capital=10000):
    """Compute key performance stats from trade log."""
    empty = {
        'total_pnl': 0, 'total_return': 0, 'sharpe': 0,
        'max_dd': 0, 'win_rate': 0, 'n_trades': 0, 'profit_factor': 0,
    }
    if df.empty or 'dollar_pnl' not in df.columns:
        return {**empty, 'n_trades': len(df)}   # show trade count even before close

    pnl = pd.to_numeric(df['dollar_pnl'], errors='coerce').dropna().values
    if len(pnl) == 0:
        return {**empty, 'n_trades': len(df)}

    cum   = np.cumsum(pnl)
    peak  = np.maximum.accumulate(cum)
    dd    = cum - peak
    wins  = pnl[pnl > 0]
    loss  = pnl[pnl < 0]
    ret   = pnl / capital * 100
    sharpe = (ret.mean() / ret.std(ddof=1) * np.sqrt(252)) if ret.std(ddof=1) > 0 else 0

    return {
        'total_pnl'    : round(cum[-1], 2),
        'total_return' : round(cum[-1] / capital * 100, 2),
        'sharpe'       : round(sharpe, 2),
        'max_dd'       : round(dd.min(), 2),
        'win_rate'     : round((pnl > 0).mean() * 100, 1),
        'n_trades'     : len(pnl),
        'profit_factor': round(wins.sum() / abs(loss.sum()), 2) if len(loss) > 0 else 0,
    }


def equity_curve(df, capital=10000):
    if df.empty or 'dollar_pnl' not in df.columns:
        return [], []
    pnl = pd.to_numeric(df['dollar_pnl'], errors='coerce').fillna(0).values
    return df['date'].tolist(), (capital + np.cumsum(pnl)).tolist()


def load_live_marks():
    """
    Load the unrealized-P&L snapshot written by sync_live_marks.py.

    This is a periodic snapshot (every ~15 min during market hours), not a
    live feed -- the dashboard runs on Render and can't reach the local IBKR
    Gateway directly. Returns (DataFrame, latest 'as_of' timestamp or None).
    """
    csv_text = _fetch_csv_text('live_marks.csv')
    if not csv_text:
        return pd.DataFrame(), None
    try:
        df = pd.read_csv(io.StringIO(csv_text))
        if df.empty:
            return df, None
        df['as_of'] = pd.to_datetime(df['as_of'], errors='coerce')
        latest = df['as_of'].max()
        return df, latest
    except Exception:
        return pd.DataFrame(), None


# ── APP ───────────────────────────────────────────────────────────────────────
app = dash.Dash(__name__, title='AlphaX Dashboard')
server = app.server  # for Render/gunicorn

CARD_STYLE_BASE = {
    'backgroundColor': '#161b22', 'borderRadius': '10px',
    'padding': '20px', 'flex': '1', 'minWidth': '200px',
}
SECTION_STYLE = {
    'backgroundColor': '#161b22', 'borderRadius': '10px',
    'padding': '20px', 'marginBottom': '25px',
}
H3_STYLE = {'color': '#58a6ff', 'marginBottom': '10px'}

# ── LAYOUT ────────────────────────────────────────────────────────────────────
app.layout = html.Div(
    style={'backgroundColor': '#0d1117', 'minHeight': '100vh',
           'fontFamily': 'Arial', 'color': '#e6edf3', 'padding': '20px'},
    children=[

        # ── Header ───────────────────────────────────────────────────────────
        html.Div(style={'textAlign': 'center', 'marginBottom': '30px'}, children=[
            html.H1('🤖 AlphaX Paper Trade Dashboard',
                    style={'color': '#58a6ff', 'marginBottom': '5px'}),
            html.P('14 Strategies  ·  IBKR Paper Account DU7922803',
                   style={'color': '#8b949e', 'fontSize': '13px', 'marginBottom': '3px'}),
            # Deploy-verification marker -- "Last updated" is computed from
            # datetime.now() on every callback regardless of which code is
            # actually running, so it can't prove a deploy landed. This is a
            # literal, static string baked into the source at deploy time --
            # if the version on the live page doesn't match what's currently
            # committed, the deploy hasn't happened yet, full stop.
            html.P('build: github-fetch-v3-cachebust', id='build-marker',
                   style={'color': '#30363d', 'fontSize': '9px', 'marginBottom': '3px'}),
            html.P(id='last-updated', style={'color': '#8b949e', 'fontSize': '12px'}),
            html.P(id='marks-updated', style={'color': '#8b949e', 'fontSize': '12px'}),
            html.P(id='fetch-status', style={'color': '#30363d', 'fontSize': '9px'}),
        ]),

        # ── Strategy Cards (row 1: original 3, row 2: new 2) ─────────────────
        html.Div([
            html.Div(style={'display': 'flex', 'gap': '15px', 'marginBottom': '15px',
                            'flexWrap': 'wrap'},
                     id='cards-row1'),
            html.Div(style={'display': 'flex', 'gap': '15px', 'marginBottom': '15px',
                            'flexWrap': 'wrap'},
                     id='cards-row2'),
            html.Div(style={'display': 'flex', 'gap': '15px', 'marginBottom': '15px',
                            'flexWrap': 'wrap'},
                     id='cards-row3'),
            html.H4('Strategy bundles (sum of their bots -- not added to the portfolio total again)',
                    style={'color': '#8b949e', 'fontSize': '12px', 'margin': '5px 0 8px 0'}),
            html.Div(style={'display': 'flex', 'gap': '15px', 'marginBottom': '15px',
                            'flexWrap': 'wrap'},
                     id='cards-bundles'),
        ], style={'marginBottom': '10px'}),

        # ── Combined Card ─────────────────────────────────────────────────────
        html.Div(id='combined-card', style={'marginBottom': '25px'}),

        # ── Equity Curves ─────────────────────────────────────────────────────
        html.Div(style=SECTION_STYLE, children=[
            html.H3('📈 Equity Curves', style=H3_STYLE),
            dcc.Graph(id='equity-chart', style={'height': '400px'}),
        ]),

        # ── Drawdown ──────────────────────────────────────────────────────────
        html.Div(style=SECTION_STYLE, children=[
            html.H3('📉 Drawdown', style=H3_STYLE),
            dcc.Graph(id='drawdown-chart', style={'height': '250px'}),
        ]),

        # ── Monthly P&L Heatmap ───────────────────────────────────────────────
        html.Div(style=SECTION_STYLE, children=[
            html.H3('📊 Monthly P&L ($) — All Strategies', style=H3_STYLE),
            dcc.Graph(id='monthly-chart', style={'height': '380px'}),
        ]),

        # ── Strategy Breakdown Bar ────────────────────────────────────────────
        html.Div(style=SECTION_STYLE, children=[
            html.H3('🏆 P&L by Strategy', style=H3_STYLE),
            dcc.Graph(id='strategy-bar', style={'height': '280px'}),
        ]),

        # ── Trade Log ─────────────────────────────────────────────────────────
        html.Div(style=SECTION_STYLE, children=[
            html.H3('📋 Trade Log', style=H3_STYLE),
            dcc.Dropdown(
                id='strategy-filter',
                options=[{'label': 'All Strategies', 'value': 'ALL'}] +
                        [{'label': s, 'value': s} for s in STRATEGIES],
                value='ALL',
                style={'backgroundColor': '#21262d', 'color': '#000',
                       'width': '320px', 'marginBottom': '12px'},
            ),
            html.Div(id='trade-table'),
        ]),

        # Auto-refresh every 5 min
        dcc.Interval(id='interval', interval=5 * 60 * 1000, n_intervals=0),
    ]
)

# ── CALLBACKS ─────────────────────────────────────────────────────────────────
def _stat_card(name, color, stats, unrealized, subtitle=None):
    """One strategy stat card (also used for bundle cards)."""
    pnl_color   = '#2ecc71' if stats['total_pnl'] >= 0 else '#e74c3c'
    unreal_color = '#2ecc71' if unrealized >= 0 else '#e74c3c'

    # ── Strategy stat card ──────────────────────────────────────────────
    card = html.Div(style={
        **CARD_STYLE_BASE,
        'borderLeft': f'4px solid {color}',
    }, children=[
        html.H4(name, style={'color': color, 'marginBottom': '10px',
                             'fontSize': '13px', 'fontWeight': 'bold'}),
        html.Div(style={'display': 'grid', 'gridTemplateColumns': '1fr 1fr',
                        'gap': '8px'}, children=[
            html.Div([html.Span('Realized P&L', style={'color': '#8b949e', 'fontSize': '11px'}),
                      html.P(f'${stats["total_pnl"]:+,.2f}',
                             style={'color': pnl_color, 'margin': '2px 0', 'fontWeight': 'bold'})]),
            html.Div([html.Span('Unrealized P&L', style={'color': '#8b949e', 'fontSize': '11px'}),
                      html.P(f'${unrealized:+,.2f}',
                             style={'color': unreal_color, 'margin': '2px 0', 'fontWeight': 'bold'})]),
            html.Div([html.Span('Return', style={'color': '#8b949e', 'fontSize': '11px'}),
                      html.P(f'{stats["total_return"]:+.2f}%',
                             style={'color': pnl_color, 'margin': '2px 0'})]),
            html.Div([html.Span('Sharpe', style={'color': '#8b949e', 'fontSize': '11px'}),
                      html.P(f'{stats["sharpe"]}', style={'margin': '2px 0'})]),
            html.Div([html.Span('Max DD', style={'color': '#8b949e', 'fontSize': '11px'}),
                      html.P(f'${stats["max_dd"]:,.2f}',
                             style={'color': '#e74c3c', 'margin': '2px 0'})]),
            html.Div([html.Span('Win Rate', style={'color': '#8b949e', 'fontSize': '11px'}),
                      html.P(f'{stats["win_rate"]}%', style={'margin': '2px 0'})]),
            html.Div([html.Span('Trades', style={'color': '#8b949e', 'fontSize': '11px'}),
                      html.P(f'{stats["n_trades"]}', style={'margin': '2px 0'})]),
        ]),
    ])
    if subtitle:
        card.children.insert(1, html.P(subtitle, style={'color': '#8b949e', 'fontSize': '10px', 'margin': '-6px 0 8px 0'}))
    return card


# 2026-10-22: the @app.callback below belongs to update_dashboard. It sat above _stat_card since 9 Oct (9837cee), so
# Dash called the card helper -> TypeError -> HTTP 500 -> empty cards and charts. Keep helpers ABOVE this decorator.
@app.callback(
    Output('last-updated',   'children'),
    Output('marks-updated',  'children'),
    Output('fetch-status',   'children'),
    Output('cards-row1',     'children'),
    Output('cards-row2',     'children'),
    Output('cards-row3',     'children'),
    Output('cards-bundles',  'children'),
    Output('combined-card',  'children'),
    Output('equity-chart',   'figure'),
    Output('drawdown-chart', 'figure'),
    Output('monthly-chart',  'figure'),
    Output('strategy-bar',   'figure'),
    Input('interval',        'n_intervals'),
)
def update_dashboard(n):
    now        = datetime.now().strftime('%Y-%m-%d %H:%M SGT')
    all_trades = []
    all_stats  = {}
    all_unrealized = {}
    strat_dfs  = {}
    cards      = {}
    eq_fig     = go.Figure()
    dd_fig     = go.Figure()

    strategy_names = list(STRATEGIES.keys())

    df_marks, marks_as_of = load_live_marks()

    # Unrealized P&L snapshot is periodic (see sync_live_marks.py docstring),
    # not real-time -- surface how stale it is so a missed sync is obvious
    # rather than silently showing outdated numbers as if they were current.
    if marks_as_of is None:
        marks_text = 'Unrealized P&L: no live marks snapshot found yet.'
    else:
        # sync_live_marks.py writes 'as_of' in US Eastern Time (now_et()) --
        # compare against ET "now" here too, not server-local time (SGT
        # locally, UTC on Render), which would silently give a bogus offset.
        now_et_naive = datetime.now(ZoneInfo('America/New_York')).replace(tzinfo=None)
        age_min = (now_et_naive - marks_as_of.to_pydatetime().replace(tzinfo=None)).total_seconds() / 60
        staleness = ' ⚠️ STALE' if age_min > 45 else ''
        marks_text = f'Unrealized P&L as of: {marks_as_of.strftime("%Y-%m-%d %H:%M")} ET{staleness}'

    for name, cfg in STRATEGIES.items():
        csv_text = _fetch_csv_text(cfg['file'])
        df       = load_trades(csv_text, cfg.get('net', False))
        stats    = compute_stats(df, cfg['capital'])
        color    = cfg['color']
        capital  = cfg['capital']
        all_stats[name] = stats
        strat_dfs[name] = df

        unrealized = 0.0
        if not df_marks.empty:
            unrealized = float(df_marks.loc[df_marks['strategy'] == name, 'unrealized_pnl'].sum())
        all_unrealized[name] = unrealized

        card = _stat_card(name, color, stats, unrealized)
        cards[name] = card

        # ── Equity curve ────────────────────────────────────────────────────
        dates, eq = equity_curve(df, capital)
        if dates:
            # Append the live mark as one extra point so open exposure shows
            # up on the curve instead of the line stopping at the last close.
            plot_dates, plot_eq = list(dates), list(eq)
            if marks_as_of is not None:
                plot_dates.append(marks_as_of)
                plot_eq.append(eq[-1] + unrealized)

            # 2026-10-22: plotted as % return on each bot's own capital (USD 10k-250k books made the USD chart unreadable);
            # retired test bots start hidden (click the legend to show them).
            vis = 'legendonly' if _is_retired(name) else True
            eq_fig.add_trace(go.Scatter(
                x=plot_dates, y=[100 * (v - capital) / capital for v in plot_eq], name=name, visible=vis,
                line=dict(color=color, width=2),
                hovertemplate='%{x}<br>%{y:+.2f}%<extra>' + name + '</extra>'
            ))
            pnl_arr = pd.to_numeric(df['dollar_pnl'], errors='coerce').fillna(0).values
            cum     = np.cumsum(pnl_arr)
            if marks_as_of is not None:
                cum = np.append(cum, cum[-1] + unrealized)
            peak    = np.maximum.accumulate(cum)
            dd_arr  = cum - peak
            dd_fig.add_trace(go.Scatter(
                x=plot_dates, y=(100 * dd_arr / capital).tolist(), name=name, visible=vis,
                line=dict(color=color, width=1.5),
                hovertemplate='%{x}<br>%{y:.2f}% of capital<extra>' + name + '</extra>'
            ))

        if not df.empty:
            df['strategy'] = name
            all_trades.append(df)

    # ── Card rows (4 / 4 / 3) ────────────────────────────────────────────────
    row1 = [cards[s] for s in strategy_names[:4] if s in cards]
    row2 = [cards[s] for s in strategy_names[4:8] if s in cards]
    row3 = [cards[s] for s in strategy_names[8:] if s in cards]

    # ── Bundle cards (sum of sleeves; display only) ─────────────────────────
    bundle_cards = []
    for bname, bcfg in BUNDLES.items():
        parts = [p for p in bcfg['parts'] if p in STRATEGIES]
        frames = [strat_dfs[p] for p in parts if not strat_dfs.get(p, pd.DataFrame()).empty]
        bdf = pd.concat(frames, ignore_index=True).sort_values('date').reset_index(drop=True) if frames else pd.DataFrame()
        bcap = sum(STRATEGIES[p]['capital'] for p in parts)
        bstats = compute_stats(bdf, bcap)
        bunreal = sum(all_unrealized.get(p, 0.0) for p in parts)
        split = ' + '.join(f"{p} {all_stats[p]['n_trades']}" for p in parts)
        bundle_cards.append(_stat_card(bname, bcfg['color'], bstats, bunreal,
                                       subtitle=f'capital ${bcap:,.0f} | trades: {split}'))

    # ── Equity chart layout ──────────────────────────────────────────────────
    _dark_layout(eq_fig, ysuffix='%')
    eq_fig.update_layout(hovermode='closest')
    eq_fig.add_hline(y=0, line_dash='dash', line_color='#8b949e', annotation_text='break-even')

    # ── Drawdown chart layout ────────────────────────────────────────────────
    _dark_layout(dd_fig, ysuffix='%')
    dd_fig.update_layout(hovermode='closest')

    # ── Combined card ────────────────────────────────────────────────────────
    combined_card = html.Div()
    total_unrealized = sum(all_unrealized.values())
    if all_trades:
        df_all       = pd.concat(all_trades, ignore_index=True)
        total_pnl    = pd.to_numeric(df_all.get('dollar_pnl', pd.Series()), errors='coerce').fillna(0).sum()
        total_trades = len(df_all)
        pnl_arr      = pd.to_numeric(df_all.get('dollar_pnl', pd.Series()), errors='coerce').dropna()
        win_rate     = round((pnl_arr > 0).mean() * 100, 1) if len(pnl_arr) > 0 else 0
        pnl_color    = '#2ecc71' if total_pnl >= 0 else '#e74c3c'
        unreal_color = '#2ecc71' if total_unrealized >= 0 else '#e74c3c'

        combined_card = html.Div(style={
            'backgroundColor': '#161b22', 'borderRadius': '10px', 'padding': '20px',
            'borderLeft': '4px solid #58a6ff', 'display': 'flex',
            'gap': '40px', 'flexWrap': 'wrap', 'marginBottom': '25px',
        }, children=[
            html.H4('📊 PORTFOLIO COMBINED',
                    style={'color': '#58a6ff', 'width': '100%', 'margin': '0 0 10px 0'}),
            html.Div([html.Span('Realized P&L',    style={'color': '#8b949e', 'fontSize': '12px'}),
                      html.H3(f'${total_pnl:+,.2f}', style={'color': pnl_color, 'margin': '2px 0'})]),
            html.Div([html.Span('Unrealized P&L',  style={'color': '#8b949e', 'fontSize': '12px'}),
                      html.H3(f'${total_unrealized:+,.2f}', style={'color': unreal_color, 'margin': '2px 0'})]),
            html.Div([html.Span('Total Trades', style={'color': '#8b949e', 'fontSize': '12px'}),
                      html.H3(str(total_trades),      style={'margin': '2px 0'})]),
            html.Div([html.Span('Win Rate',     style={'color': '#8b949e', 'fontSize': '12px'}),
                      html.H3(f'{win_rate}%',         style={'margin': '2px 0'})]),
            html.Div([html.Span('Strategies',   style={'color': '#8b949e', 'fontSize': '12px'}),
                      html.H3(f'{len(STRATEGIES)}',   style={'margin': '2px 0'})]),
        ])

    # ── Monthly heatmap ──────────────────────────────────────────────────────
    monthly_fig = go.Figure()
    if all_trades:
        df_all       = pd.concat(all_trades, ignore_index=True)
        df_all['year']  = pd.to_datetime(df_all['date']).dt.year
        df_all['month'] = pd.to_datetime(df_all['date']).dt.strftime('%b')
        pnl_col = pd.to_numeric(df_all.get('dollar_pnl', pd.Series(dtype=float)), errors='coerce').fillna(0)
        df_all['dollar_pnl_num'] = pnl_col
        pivot = df_all.groupby(['year', 'month'])['dollar_pnl_num'].sum().unstack(fill_value=0)
        month_order = ['Jan','Feb','Mar','Apr','May','Jun',
                       'Jul','Aug','Sep','Oct','Nov','Dec']
        cols  = [m for m in month_order if m in pivot.columns]
        pivot = pivot[cols]
        monthly_fig = go.Figure(go.Heatmap(
            z=pivot.values.tolist(),
            x=pivot.columns.tolist(),
            y=[str(y) for y in pivot.index.tolist()],
            colorscale='RdYlGn', zmid=0,
            text=[[f'${v:,.0f}' for v in row] for row in pivot.values],
            texttemplate='%{text}',
            hovertemplate='%{y} %{x}: $%{z:,.2f}<extra></extra>',
        ))
        _dark_layout(monthly_fig)

    # ── Strategy P&L bar chart ───────────────────────────────────────────────
    bar_fig = go.Figure()
    bar_names  = list(all_stats.keys())
    bar_values = [all_stats[s]['total_pnl'] for s in bar_names]
    bar_colors = [STRATEGIES[s]['color'] for s in bar_names]
    bar_fig.add_trace(go.Bar(
        x=bar_names, y=bar_values,
        marker_color=bar_colors,
        text=[f'${v:+,.0f}' for v in bar_values],
        textposition='outside',
        hovertemplate='%{x}<br>P&L: $%{y:,.2f}<extra></extra>',
    ))
    bar_fig.add_hline(y=0, line_color='#8b949e', line_width=1)
    _dark_layout(bar_fig, yprefix='$')
    bar_fig.update_layout(showlegend=False, bargap=0.35)

    failures = {f: s for f, s in _fetch_status_by_file.items() if s.startswith('FAILED')}
    if not _fetch_status_by_file:
        fetch_status_text = 'fetch status: (no fetch yet)'
    elif failures:
        fetch_status_text = (
            f'fetch status: {len(failures)}/{len(_fetch_status_by_file)} FAILED -- ' +
            '; '.join(f'{f}: {s}' for f, s in failures.items())
        )
    else:
        marks_detail = _fetch_status_by_file.get('live_marks.csv', '')
        fetch_status_text = f'fetch status: all {len(_fetch_status_by_file)} files OK from github | {marks_detail}'

    return (
        f'Last updated: {now}',
        marks_text,
        fetch_status_text,
        row1,
        row2,
        row3,
        bundle_cards,
        combined_card,
        eq_fig,
        dd_fig,
        monthly_fig,
        bar_fig,
    )


@app.callback(
    Output('trade-table', 'children'),
    Input('strategy-filter', 'value'),
    Input('interval',        'n_intervals'),
)
def update_table(strategy_filter, n):
    all_trades = []
    for name, cfg in STRATEGIES.items():
        csv_text = _fetch_csv_text(cfg['file'])
        df       = load_trades(csv_text, cfg.get('net', False))
        if not df.empty:
            df['strategy'] = name
            all_trades.append(df)

    if not all_trades:
        return html.P('No trades yet — run the strategies at 9:15pm SGT!',
                      style={'color': '#8b949e', 'textAlign': 'center', 'padding': '20px'})

    df_all = pd.concat(all_trades, ignore_index=True)

    if strategy_filter != 'ALL':
        df_all = df_all[df_all['strategy'] == strategy_filter]

    if df_all.empty:
        return html.P('No trades for selected strategy.', style={'color': '#8b949e'})

    # Base columns always shown — include status so we can style by it
    base_cols = ['date', 'strategy', 'symbol', 'direction', 'shares',
                 'est_entry', 'stop', 'tp', 'dollar_pnl', 'ibkr_costs', 'status']

    # Add strategy-specific signal columns when filtering to one strategy
    extra = []
    if strategy_filter != 'ALL' and strategy_filter in EXTRA_COLS:
        extra = EXTRA_COLS[strategy_filter]

    show_cols = base_cols + extra
    show_cols = [c for c in show_cols if c in df_all.columns]
    df_show   = df_all[show_cols].copy().sort_values('date', ascending=False)

    # Format for display
    for col, fmt in [('dollar_pnl', lambda x: f'${x:+,.2f}' if pd.notna(x) else '—'),
                     ('ibkr_costs', lambda x: f'${x:,.2f}'  if pd.notna(x) else '—'),
                     ('est_entry',  lambda x: f'${x:.2f}'   if pd.notna(x) else '—'),
                     ('stop',       lambda x: f'${x:.2f}'   if pd.notna(x) else '—'),
                     ('tp',         lambda x: f'${x:.2f}'   if pd.notna(x) else '—'),
                     ('z_score',    lambda x: f'{x:.3f}'    if pd.notna(x) else '—'),
                     ('eod_nope',   lambda x: f'{x:.6f}'    if pd.notna(x) else '—'),
                     ('reaction_pct', lambda x: f'{x:+.1f}%' if pd.notna(x) else '—'),
                     ('expected_pct', lambda x: f'{x:.1f}%'  if pd.notna(x) else '—')]:
        if col in df_show.columns:
            df_show[col] = df_show[col].apply(fmt)

    df_show = df_show.rename(columns={'dollar_pnl': 'Net P&L', 'ibkr_costs': 'IBKR Costs'})
    df_show.columns = [c if c in ('Net P&L', 'IBKR Costs') else c.replace('_', ' ').title() for c in df_show.columns]

    return dash_table.DataTable(
        data=df_show.to_dict('records'),
        columns=[{'name': c, 'id': c} for c in df_show.columns],
        style_table={'overflowX': 'auto'},
        style_header={
            'backgroundColor': '#21262d', 'color': '#58a6ff',
            'fontWeight': 'bold', 'border': '1px solid #30363d',
        },
        style_cell={
            'backgroundColor': '#0d1117', 'color': '#e6edf3',
            'border': '1px solid #21262d', 'fontSize': '13px',
            'padding': '8px', 'textAlign': 'center',
        },
        style_data_conditional=[
            # Closed / cancelled rows — dim everything to grey first
            {'if': {'filter_query': '{Status} = "closed" || {Status} = "cancelled" || {Status} = "closed_pending"'},
             'color': '#555e6b', 'backgroundColor': '#0d1117'},
            # Open rows — colour by direction
            {'if': {'filter_query': '{Status} = "open" && {Direction} = "LONG"'},  'color': '#2ecc71'},
            {'if': {'filter_query': '{Status} = "open" && {Direction} = "SHORT"'}, 'color': '#e74c3c'},
            # PnL colouring (takes precedence for the PnL cell on closed rows)
            {'if': {'filter_query': '{Dollar Pnl} contains "+"', 'column_id': 'Dollar Pnl'}, 'color': '#2ecc71'},
            {'if': {'filter_query': '{Dollar Pnl} contains "-"', 'column_id': 'Dollar Pnl'}, 'color': '#e74c3c'},
            # Highlight status badge
            {'if': {'filter_query': '{Status} = "open"',   'column_id': 'Status'}, 'color': '#f59e0b', 'fontWeight': 'bold'},
            {'if': {'filter_query': '{Status} = "closed"', 'column_id': 'Status'}, 'color': '#555e6b'},
        ],
        page_size=25,
        sort_action='native',
        filter_action='native',
    )


# ── SHARED LAYOUT HELPER ──────────────────────────────────────────────────────
def _dark_layout(fig, yprefix='', ysuffix=''):
    fig.update_layout(
        paper_bgcolor='#161b22', plot_bgcolor='#0d1117',
        font=dict(color='#e6edf3'),
        legend=dict(bgcolor='#161b22', bordercolor='#30363d'),
        xaxis=dict(gridcolor='#21262d'),
        yaxis=dict(gridcolor='#21262d',
                   tickprefix=yprefix if yprefix else '', ticksuffix=ysuffix),
        hovermode='x unified',
        margin=dict(l=55, r=20, t=20, b=40),
    )


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=8050)
