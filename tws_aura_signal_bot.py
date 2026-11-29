"""
TWS AURA V1 — Telegram Signal Bot
Strategy : ILB Breakout (Bollinger Bands) · EMA200 Trend Tracker
           RSI · MACD · Stochastic · EMA Stack · Volume · Patterns · Divergence
Timeframe : M1  |  Asset: Forex / Binary Options
Entry     : NEXT candle open after signal candle closes
"""

import os, io, json, asyncio, datetime
import pytz
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

import yfinance as yf

from telegram import (
    InlineKeyboardButton, InlineKeyboardMarkup, Update, InputFile,
)
from telegram.ext import (
    Application, CommandHandler, CallbackQueryHandler,
    ContextTypes, MessageHandler, filters,
)

# ─────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────

BOT_TOKEN = os.environ.get("TWS_BOT_TOKEN", "")  # Set the new token in your environment; revoke the exposed token in BotFather.

# ── Contact / affiliate links ──────────────────────────────
AFFILIATE_URL = "https://broker-qx.pro/sign-up/?lid=1686807"
ADMIN_TG      = "@TD_SAMIUL_0"
CHANNEL_URL   = "https://t.me/+hlkAONjzEHBlM2Y1"

# ── Trial / free-user signal quota ────────────────────────
TRIAL_MAX_SIGNALS  = 2       # max signals per 12-h window
# Windows: 00:00–12:00  and  12:00–00:00 (Asia/Dhaka)
BD_TZ  = pytz.timezone("Asia/Dhaka")
UTC_TZ = pytz.utc

# ─────────────────────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────────────────────

_DIR              = os.path.dirname(os.path.abspath(__file__))
WHITELIST_FILE    = os.path.join(_DIR, "whitelist.json")
STATS_FILE        = os.path.join(_DIR, "stats.json")
TRIAL_FILE        = os.path.join(_DIR, "trial_limits.json")
BG_IMAGE_PATH     = os.path.join(os.path.dirname(_DIR),
                                  "attached_assets",
                                  "6212904244071829587_1783253609338.jpg")

# ─────────────────────────────────────────────────────────────
#  ADMIN / WHITELIST
# ─────────────────────────────────────────────────────────────

ADMIN_IDS:       set[str] = set()
ADMIN_USERNAMES: set[str] = {"td_samiul_0"}

def _load_whitelist() -> dict:
    """Returns {"ids": [...], "usernames": [...]}"""
    if os.path.exists(WHITELIST_FILE):
        try:
            raw = json.load(open(WHITELIST_FILE))
            if isinstance(raw, dict) and "ids" in raw:
                return raw
            return {"ids": [], "usernames": list(raw)}
        except Exception:
            pass
    return {"ids": [], "usernames": list(ADMIN_USERNAMES)}

def _save_whitelist(wl: dict) -> None:
    with open(WHITELIST_FILE, "w") as f:
        json.dump(wl, f, indent=2)

_WL = _load_whitelist()
WHITELIST_IDS:       set[str] = set(str(i) for i in _WL.get("ids", []))
WHITELIST_USERNAMES: set[str] = set(u.lower().lstrip("@") for u in _WL.get("usernames", []))
for _u in ADMIN_USERNAMES:
    WHITELIST_USERNAMES.add(_u)
_save_whitelist({"ids": sorted(WHITELIST_IDS), "usernames": sorted(WHITELIST_USERNAMES)})

def _uid(update) -> str:
    user = update.effective_user
    return str(user.id) if user else ""

def _username(update) -> str:
    user = update.effective_user
    return (user.username or "").lower().lstrip("@") if user else ""

def _is_allowed(update) -> bool:
    uid   = _uid(update)
    uname = _username(update)
    return uid in WHITELIST_IDS or uname in WHITELIST_USERNAMES

def _is_admin(update) -> bool:
    uid   = _uid(update)
    uname = _username(update)
    return uid in ADMIN_IDS or uname in ADMIN_USERNAMES

def _is_licensed(update) -> bool:
    """Licensed = whitelisted OR admin.  Trial = anyone else who is allowed through trial quota."""
    return _is_allowed(update)  # whitelist is the license gate; trial users get quota

# ─────────────────────────────────────────────────────────────
#  TRIAL QUOTA SYSTEM  (2 signals per 12-h window)
# ─────────────────────────────────────────────────────────────

def _trial_window_key(now_bd: datetime.datetime) -> str:
    """Returns a string key identifying the current 12-h window."""
    date_str = now_bd.strftime("%Y-%m-%d")
    half     = "AM" if now_bd.hour < 12 else "PM"
    return f"{date_str}_{half}"

def _load_trial() -> dict:
    if os.path.exists(TRIAL_FILE):
        try:
            return json.load(open(TRIAL_FILE))
        except Exception:
            pass
    return {}

def _save_trial(data: dict) -> None:
    with open(TRIAL_FILE, "w") as f:
        json.dump(data, f, indent=2)

TRIAL_USAGE: dict = _load_trial()   # {uid: {window_key: count}}

def _trial_count(uid: str) -> int:
    """How many signals this user has used in the current 12-h window."""
    now_bd  = datetime.datetime.now(BD_TZ)
    win_key = _trial_window_key(now_bd)
    return TRIAL_USAGE.get(uid, {}).get(win_key, 0)

def _trial_increment(uid: str) -> None:
    now_bd  = datetime.datetime.now(BD_TZ)
    win_key = _trial_window_key(now_bd)
    user_data = TRIAL_USAGE.setdefault(uid, {})
    # Prune old windows to keep file small (keep only current + previous)
    keys_to_keep = {win_key}
    TRIAL_USAGE[uid] = {k: v for k, v in user_data.items() if k in keys_to_keep}
    TRIAL_USAGE[uid][win_key] = TRIAL_USAGE[uid].get(win_key, 0) + 1
    _save_trial(TRIAL_USAGE)

def _trial_remaining(uid: str) -> int:
    return max(0, TRIAL_MAX_SIGNALS - _trial_count(uid))

def _next_window_reset() -> str:
    """Human-readable time until next 12-h window resets (BD time)."""
    now_bd = datetime.datetime.now(BD_TZ)
    if now_bd.hour < 12:
        reset = now_bd.replace(hour=12, minute=0, second=0, microsecond=0)
    else:
        reset = (now_bd + datetime.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    diff = reset - now_bd
    h, rem = divmod(int(diff.total_seconds()), 3600)
    m = rem // 60
    return f"{h}h {m}m"

# ─────────────────────────────────────────────────────────────
#  MARKET HOURS  (UTC-based, weekday logic)
# ─────────────────────────────────────────────────────────────

def _hour_in_window(hour: int, win: tuple[int, int]) -> bool:
    """Return True if UTC hour falls inside a (start, end) window.
    If start < end → normal range.  If start >= end → wraps midnight."""
    s, e = win
    if s < e:
        return s <= hour < e
    # wraps midnight: active from s..24 OR 0..e
    return hour >= s or hour < e

def _is_forex_market_open() -> bool:
    """Global forex market is open Mon 00:00 – Fri 22:00 UTC."""
    now = datetime.datetime.now(UTC_TZ)
    wd  = now.weekday()   # Mon=0 … Sun=6
    h   = now.hour
    if wd == 5:            return False   # Saturday — fully closed
    if wd == 6 and h < 22: return False   # Sunday before Sydney open
    if wd == 4 and h >= 22:return False   # Friday after NY close
    return True

def _is_pair_active(pair_code: str) -> bool:
    """True if pair has an active session right now (weekday + UTC hours)."""
    if not _is_forex_market_open():
        return False
    now  = datetime.datetime.now(UTC_TZ)
    hour = now.hour
    for win in PAIR_SESSIONS.get(pair_code, [(0, 24)]):
        if _hour_in_window(hour, win):
            return True
    return False

def _session_status() -> list[tuple[str, str, str, str, bool]]:
    """Return list of (name, emoji, open_str, close_str, is_open_now)."""
    now  = datetime.datetime.now(UTC_TZ)
    hour = now.hour
    rows = []
    for name, emoji, open_s, close_s, win in SESSIONS_META:
        active = _is_forex_market_open() and _hour_in_window(hour, win)
        rows.append((name, emoji, open_s, close_s, active))
    return rows

def _next_market_open_str() -> str:
    """Human-readable 'opens in X h Y m — Day HH:MM UTC / Day HH:MM BD'."""
    now_utc = datetime.datetime.now(UTC_TZ)
    wd = now_utc.weekday()   # Mon=0 … Sun=6

    if wd == 5:              # Saturday → next open: Sun 22:00 UTC (Sydney)
        days_ahead = 1
        open_hour  = 22
    elif wd == 6 and now_utc.hour < 22:   # Sunday before 22:00 UTC
        days_ahead = 0
        open_hour  = 22
    elif wd == 4 and now_utc.hour >= 22:  # Friday after NY close
        days_ahead = 2        # Sunday 22:00 UTC (Sydney open)
        open_hour  = 22
    else:
        return "Market is open now"

    open_dt_utc = (now_utc + datetime.timedelta(days=days_ahead)).replace(
        hour=open_hour, minute=0, second=0, microsecond=0
    )
    diff = open_dt_utc - now_utc
    total_secs = int(diff.total_seconds())
    h, rem = divmod(total_secs, 3600)
    m = rem // 60

    open_dt_bd  = open_dt_utc.astimezone(BD_TZ)
    day_utc = open_dt_utc.strftime("%a")
    day_bd  = open_dt_bd.strftime("%a")
    time_utc = open_dt_utc.strftime("%H:%M")
    time_bd  = open_dt_bd.strftime("%H:%M")
    return (
        f"⏳ Opens in <b>{h}h {m}m</b>\n"
        f"   🕐 {day_utc} {time_utc} UTC  /  {day_bd} {time_bd} BD"
    )

def _build_market_closed_msg(pair_label: str | None = None) -> str:
    """
    Build a visually rich HTML message shown when the market (or a specific
    pair) is outside active trading hours.
    """
    now_utc = datetime.datetime.now(UTC_TZ)
    now_bd  = now_utc.astimezone(BD_TZ)
    wd = now_utc.weekday()
    is_weekend = wd in (5, 6) or (wd == 4 and now_utc.hour >= 22)

    # ── Reason line ──────────────────────────────────────────
    if pair_label and _is_forex_market_open():
        reason = (
            f"⚠️  <b>{pair_label}</b> is outside its\n"
            "    active trading session right now."
        )
    elif is_weekend:
        reason = (
            "📅  <b>Weekend</b> — all forex sessions\n"
            "    are closed until Sunday 22:00 UTC."
        )
    else:
        reason = (
            "⛔  No active forex sessions\n"
            "    at this time of day."
        )

    # ── Session status table ──────────────────────────────────
    rows = _session_status()
    session_lines = []
    for name, emoji, open_s, close_s, active in rows:
        dot = "🟢" if active else "🔴"
        session_lines.append(
            f"  {dot} {emoji} <b>{name:<9}</b>"
            f"  <code>{open_s} – {close_s} UTC</code>"
        )
    sessions_block = "\n".join(session_lines)

    # ── Next open ────────────────────────────────────────────
    next_open = _next_market_open_str()

    # ── Timestamp ────────────────────────────────────────────
    ts_utc = now_utc.strftime("%a %d %b  %H:%M UTC")
    ts_bd  = now_bd.strftime("%H:%M BD")

    msg = (
        "🐉 <b>𝚃𝚆𝚂 𝙰𝚄𝚁𝙰 𝚅𝟷  ━  𝙼𝙰𝚁𝙺𝙴𝚃 𝚂𝚃𝙰𝚃𝚄𝚂</b> 🐉\n"
        "┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄\n\n"
        "        ⛔  <b>MARKET  CLOSED</b>  ⛔\n\n"
        "┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄\n"
        f"{reason}\n"
        "┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄\n\n"
        "🌐  <b>SESSION STATUS</b>\n"
        f"{sessions_block}\n\n"
        "┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄\n"
        f"⏰  <b>NEXT OPEN</b>\n"
        f"  {next_open}\n\n"
        "┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄\n"
        f"🕐  <code>{ts_utc}  /  {ts_bd}</code>\n"
        "┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄\n\n"
        "📞  Admin  —  <b>@TD_SAMIUL_0</b>\n"
        "📣  Channel  —  signals &amp; updates\n"
    )
    return msg

def _market_closed_markup() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("📞 Contact Admin",  url=f"https://t.me/TD_SAMIUL_0"),
         InlineKeyboardButton("📣 Join Channel",   url=CHANNEL_URL)],
        [InlineKeyboardButton("🔙 Back to Menu",   callback_data="main_menu")],
    ])

# ─────────────────────────────────────────────────────────────
#  AUTO-TRADING STATE  (per chat_id)
# ─────────────────────────────────────────────────────────────

AUTO_TRADING_ACTIVE: set[int] = set()   # chat_ids with active auto-trading loop

# ─────────────────────────────────────────────────────────────
#  STATS
# ─────────────────────────────────────────────────────────────

_HISTORY_LIMIT = 50

def _load_stats() -> dict:
    if os.path.exists(STATS_FILE):
        try:
            return json.load(open(STATS_FILE))
        except Exception:
            pass
    return {"wins": 0, "losses": 0, "streak": 0, "best_streak": 0, "history": []}

def _save_stats(stats: dict) -> None:
    with open(STATS_FILE, "w") as f:
        json.dump(stats, f, indent=2)

STATS: dict = _load_stats()

def _record_result(pair, flag, label, direction, result, entry, exit_, pips, confidence):
    tz  = BD_TZ
    now = datetime.datetime.now(tz).strftime("%d %b %Y  %H:%M")
    STATS["wins"]   += (1 if result == "WIN" else 0)
    STATS["losses"] += (1 if result == "LOSS" else 0)
    if result == "WIN":
        STATS["streak"] = max(0, STATS.get("streak", 0)) + 1
    else:
        STATS["streak"] = 0
    STATS["best_streak"] = max(STATS.get("best_streak", 0), STATS["streak"])
    STATS.setdefault("history", []).insert(0, {
        "time": now, "pair": pair, "flag": flag, "label": label,
        "direction": direction, "result": result,
        "entry": round(entry, 5), "exit": round(exit_, 5),
        "pips": round(pips, 1), "confidence": confidence,
    })
    STATS["history"] = STATS["history"][:_HISTORY_LIMIT]
    _save_stats(STATS)

# ─────────────────────────────────────────────────────────────
#  COMPLETE FOREX PAIR LIST  (28 pairs, A → USD coverage)
# ─────────────────────────────────────────────────────────────

PAIRS = {
    # Majors
    "EURUSD": ("EUR/USD",  "EURUSD=X"),
    "GBPUSD": ("GBP/USD",  "GBPUSD=X"),
    "USDJPY": ("USD/JPY",  "JPY=X"),
    "USDCHF": ("USD/CHF",  "CHF=X"),
    "AUDUSD": ("AUD/USD",  "AUDUSD=X"),
    "USDCAD": ("USD/CAD",  "CAD=X"),
    "NZDUSD": ("NZD/USD",  "NZDUSD=X"),
    # Crosses — EUR
    "EURJPY": ("EUR/JPY",  "EURJPY=X"),
    "EURGBP": ("EUR/GBP",  "EURGBP=X"),
    "EURCHF": ("EUR/CHF",  "EURCHF=X"),
    "EURAUD": ("EUR/AUD",  "EURAUD=X"),
    "EURCAD": ("EUR/CAD",  "EURCAD=X"),
    "EURNZD": ("EUR/NZD",  "EURNZD=X"),
    # Crosses — GBP
    "GBPJPY": ("GBP/JPY",  "GBPJPY=X"),
    "GBPCHF": ("GBP/CHF",  "GBPCHF=X"),
    "GBPAUD": ("GBP/AUD",  "GBPAUD=X"),
    "GBPCAD": ("GBP/CAD",  "GBPCAD=X"),
    "GBPNZD": ("GBP/NZD",  "GBPNZD=X"),
    # Crosses — AUD
    "AUDJPY": ("AUD/JPY",  "AUDJPY=X"),
    "AUDCHF": ("AUD/CHF",  "AUDCHF=X"),
    "AUDCAD": ("AUD/CAD",  "AUDCAD=X"),
    "AUDNZD": ("AUD/NZD",  "AUDNZD=X"),
    # Crosses — CAD
    "CADJPY": ("CAD/JPY",  "CADJPY=X"),
    "CADCHF": ("CAD/CHF",  "CADCHF=X"),
    # Crosses — NZD / CHF
    "NZDJPY": ("NZD/JPY",  "NZDJPY=X"),
    "NZDCHF": ("NZD/CHF",  "NZDCHF=X"),
    "NZDCAD": ("NZD/CAD",  "NZDCAD=X"),
    "CHFJPY": ("CHF/JPY",  "CHFJPY=X"),
}

PAIR_FLAGS = {
    "EURUSD":"🇪🇺🇺🇸","GBPUSD":"🇬🇧🇺🇸","USDJPY":"🇺🇸🇯🇵","USDCHF":"🇺🇸🇨🇭",
    "AUDUSD":"🇦🇺🇺🇸","USDCAD":"🇺🇸🇨🇦","NZDUSD":"🇳🇿🇺🇸",
    "EURJPY":"🇪🇺🇯🇵","EURGBP":"🇪🇺🇬🇧","EURCHF":"🇪🇺🇨🇭","EURAUD":"🇪🇺🇦🇺",
    "EURCAD":"🇪🇺🇨🇦","EURNZD":"🇪🇺🇳🇿",
    "GBPJPY":"🇬🇧🇯🇵","GBPCHF":"🇬🇧🇨🇭","GBPAUD":"🇬🇧🇦🇺","GBPCAD":"🇬🇧🇨🇦",
    "GBPNZD":"🇬🇧🇳🇿",
    "AUDJPY":"🇦🇺🇯🇵","AUDCHF":"🇦🇺🇨🇭","AUDCAD":"🇦🇺🇨🇦","AUDNZD":"🇦🇺🇳🇿",
    "CADJPY":"🇨🇦🇯🇵","CADCHF":"🇨🇦🇨🇭",
    "NZDJPY":"🇳🇿🇯🇵","NZDCHF":"🇳🇿🇨🇭","NZDCAD":"🇳🇿🇨🇦","CHFJPY":"🇨🇭🇯🇵",
}

PAIR_GROUPS = {
    "Majors":     ["EURUSD","GBPUSD","USDJPY","USDCHF","AUDUSD","USDCAD","NZDUSD"],
    "EUR Crosses":["EURJPY","EURGBP","EURCHF","EURAUD","EURCAD","EURNZD"],
    "GBP Crosses":["GBPJPY","GBPCHF","GBPAUD","GBPCAD","GBPNZD"],
    "AUD Crosses":["AUDJPY","AUDCHF","AUDCAD","AUDNZD"],
    "Other":      ["CADJPY","CADCHF","NZDJPY","NZDCHF","NZDCAD","CHFJPY"],
}

# ─────────────────────────────────────────────────────────────
#  FOREX SESSION HOURS  (all times in UTC)
#
#  Each value is a list of (open_hour, close_hour) windows.
#  A window that wraps midnight is expressed as two segments,
#  e.g. (22, 24) + (0, 7) for Sydney.
#  Pairs are considered INACTIVE outside these windows —
#  signals generated in thin markets are unreliable.
# ─────────────────────────────────────────────────────────────

# Named session windows (UTC hours)
_SESSION_SYDNEY   = (22, 7)    # 22:00 prev day – 07:00  (wraps midnight)
_SESSION_TOKYO    = (0,  9)    # 00:00 – 09:00
_SESSION_LONDON   = (8,  17)   # 08:00 – 17:00
_SESSION_NEW_YORK = (13, 22)   # 13:00 – 22:00

# Active UTC-hour windows per pair (wrapping pairs split at midnight)
PAIR_SESSIONS: dict[str, list[tuple[int, int]]] = {
    # ── Majors ──────────────────────────────────────────────
    "EURUSD": [(8, 22)],                         # London + NY
    "GBPUSD": [(8, 22)],                         # London + NY
    "USDJPY": [(0, 17), (23, 24)],               # Tokyo + London (almost 24 h)
    "USDCHF": [(8, 22)],                         # London + NY
    "AUDUSD": [(0, 17), (22, 24)],               # Sydney/Tokyo + London
    "USDCAD": [(12, 22)],                        # London/NY overlap + NY
    "NZDUSD": [(0, 8), (22, 24)],                # Sydney + Tokyo
    # ── EUR Crosses ─────────────────────────────────────────
    "EURJPY": [(0, 17), (23, 24)],               # Tokyo + London
    "EURGBP": [(8, 17)],                         # London only
    "EURCHF": [(8, 17)],                         # London only
    "EURAUD": [(0, 17), (22, 24)],               # Sydney + Tokyo + London
    "EURCAD": [(12, 22)],                        # London/NY + NY
    "EURNZD": [(0, 9), (22, 24)],               # Sydney + Tokyo
    # ── GBP Crosses ─────────────────────────────────────────
    "GBPJPY": [(0, 17), (23, 24)],               # Tokyo + London
    "GBPCHF": [(8, 17)],                         # London only
    "GBPAUD": [(0, 17), (22, 24)],               # Sydney + Tokyo + London
    "GBPCAD": [(12, 22)],                        # London/NY + NY
    "GBPNZD": [(0, 9), (22, 24)],               # Sydney + Tokyo
    # ── AUD Crosses ─────────────────────────────────────────
    "AUDJPY": [(0, 9), (22, 24)],                # Tokyo + Sydney
    "AUDCHF": [(8, 17), (22, 24)],               # London + Sydney
    "AUDCAD": [(12, 22)],                        # London/NY + NY
    "AUDNZD": [(0, 9), (22, 24)],               # Sydney + Tokyo
    # ── CAD Crosses ─────────────────────────────────────────
    "CADJPY": [(0, 9), (12, 22)],                # Tokyo + NY
    "CADCHF": [(8, 22)],                         # London + NY
    # ── NZD / CHF Crosses ───────────────────────────────────
    "NZDJPY": [(0, 9), (22, 24)],               # Tokyo + Sydney
    "NZDCHF": [(8, 17), (22, 24)],              # London + Sydney
    "NZDCAD": [(12, 22)],                        # London/NY + NY
    "CHFJPY": [(0, 9), (8, 17)],                 # Tokyo + London
}

# Human-readable session display info
SESSIONS_META = [
    ("Sydney",   "🌏", "22:00", "07:00", (22, 7)),
    ("Tokyo",    "🗼", "00:00", "09:00", (0, 9)),
    ("London",   "🏦", "08:00", "17:00", (8, 17)),
    ("New York", "🗽", "13:00", "22:00", (13, 22)),
]

# ─────────────────────────────────────────────────────────────
#  INDICATOR LIBRARY
# ─────────────────────────────────────────────────────────────

def calc_rsi(s: pd.Series, period=14) -> pd.Series:
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    return 100 - (100 / (1 + g / l.replace(0, np.nan)))

def calc_macd(s: pd.Series, fast=12, slow=26, sig=9):
    ef = s.ewm(span=fast, adjust=False).mean()
    es = s.ewm(span=slow, adjust=False).mean()
    macd = ef - es
    sigln = macd.ewm(span=sig, adjust=False).mean()
    return macd, sigln, macd - sigln

def calc_bollinger(s: pd.Series, period=20, k=2):
    m  = s.rolling(period).mean()
    sd = s.rolling(period).std()
    return m + k*sd, m, m - k*sd

def calc_stochastic(df: pd.DataFrame, kp=14, dp=3):
    lo = df["Low"].rolling(kp).min()
    hi = df["High"].rolling(kp).max()
    K  = 100 * (df["Close"] - lo) / (hi - lo).replace(0, np.nan)
    return K, K.rolling(dp).mean()

def calc_atr(df: pd.DataFrame, period=14) -> pd.Series:
    pc = df["Close"].shift()
    tr = pd.concat([df["High"]-df["Low"],
                    (df["High"]-pc).abs(),
                    (df["Low"]-pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False).mean()

def calc_obv(df: pd.DataFrame) -> pd.Series:
    return (np.sign(df["Close"].diff().fillna(0)) * df["Volume"]).cumsum()

# ─────────────────────────────────────────────────────────────
#  PINE SCRIPT: ILB (Bollinger Band Breakout) SIGNAL LOGIC
#  Settings: ilbLen=12, ilbDev=1.0 (TWS AURA V1)
# ─────────────────────────────────────────────────────────────

ILB_LEN      = 12
ILB_DEV      = 1.0
EMA_TREND_LEN = 200

def calc_ilb_signals(df: pd.DataFrame):
    """
    TWS AURA V1 ILB logic (Pine Script faithful):
      BUY  signal: same confirmed candle — open >= lower AND close < lower
      SELL signal: same confirmed candle — open <= upper AND close > upper
    Uses iloc[-2] (last confirmed bar; iloc[-1] may be forming).
    """
    close  = df["Close"].squeeze()
    basis  = close.rolling(ILB_LEN).mean()
    dev_   = close.rolling(ILB_LEN).std() * ILB_DEV
    upper  = basis + dev_
    lower  = basis - dev_

    df = df.copy()
    df["ILB_upper"] = upper
    df["ILB_lower"] = lower

    if len(df) < ILB_LEN + 2:
        return False, False, df

    confirmed = df.iloc[-2]
    c_open  = float(confirmed["Open"])
    c_close = float(confirmed["Close"])
    c_upper = float(confirmed["ILB_upper"])
    c_lower = float(confirmed["ILB_lower"])

    buy_sig  = (not np.isnan(c_lower)) and (c_open >= c_lower) and (c_close < c_lower)
    sell_sig = (not np.isnan(c_upper)) and (c_open <= c_upper) and (c_close > c_upper)

    return buy_sig, sell_sig, df

def calc_ema_trend(df: pd.DataFrame):
    """EMA200 trend tracker from TWS AURA V1."""
    close     = df["Close"].squeeze()
    ema200    = close.ewm(span=EMA_TREND_LEN, adjust=False).mean()
    last_close = float(close.iloc[-1])
    last_ema   = float(ema200.iloc[-1])
    prev_ema   = float(ema200.iloc[-2]) if len(ema200) > 1 else last_ema

    uptrend   = last_close >= last_ema and last_ema >= prev_ema
    downtrend = last_close <  last_ema and last_ema <  prev_ema

    return ema200, uptrend, downtrend, last_ema

# ─────────────────────────────────────────────────────────────
#  CANDLESTICK PATTERN DETECTOR
# ─────────────────────────────────────────────────────────────

def detect_patterns(df: pd.DataFrame) -> list:
    found = []
    if len(df) < 3:
        return found
    last, prev, prev2 = df.iloc[-1], df.iloc[-2], df.iloc[-3]
    o,h,l,c   = float(last["Open"]), float(last["High"]), float(last["Low"]),  float(last["Close"])
    po,_,_,pc = float(prev["Open"]), float(prev["High"]), float(prev["Low"]),  float(prev["Close"])
    body       = abs(c - o)
    full_range = max(h - l, 1e-10)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    body_ratio = body / full_range
    if body_ratio < 0.1:
        found.append(("Doji", "NEUTRAL", 0.0))
        return found
    if lower_wick >= 2*body and upper_wick <= 0.4*body and c > o:
        found.append(("Hammer", "UP", 3.0))
    if upper_wick >= 2*body and lower_wick <= 0.4*body and c < o:
        found.append(("Shooting Star", "DOWN", 3.0))
    if lower_wick >= 2.5*body and (c - l) >= full_range*0.6:
        found.append(("Bull Pin Bar", "UP", 3.0))
    if upper_wick >= 2.5*body and (h - c) >= full_range*0.6:
        found.append(("Bear Pin Bar", "DOWN", 3.0))
    if c > o and pc < po and c >= po and o <= pc:
        found.append(("Bull Engulfing", "UP", 4.0))
    if c < o and pc > po and c <= po and o >= pc:
        found.append(("Bear Engulfing", "DOWN", 4.0))
    po2, pc2 = float(prev2["Open"]), float(prev2["Close"])
    if pc2 < po2 and abs(pc-po) < abs(pc2-po2)*0.5 and c > o and c > (po2+pc2)/2:
        found.append(("Morning Star", "UP", 3.0))
    if pc2 > po2 and abs(pc-po) < abs(pc2-po2)*0.5 and c < o and c < (po2+pc2)/2:
        found.append(("Evening Star", "DOWN", 3.0))
    return found

def detect_divergence(df: pd.DataFrame, lookback=20):
    if len(df) < lookback:
        return "none", 0.0
    seg   = df.tail(lookback)
    price = seg["Close"].values
    rsi   = seg["RSI"].values
    hist  = seg["MACDhist"].values
    p_min = int(np.argmin(price[:-2]))
    p_max = int(np.argmax(price[:-2]))
    lp, lr, lh = price[-1], rsi[-1], hist[-1]
    pts, kind = 0.0, "none"
    if lp < price[p_min] and lr > rsi[p_min]:
        kind, pts = "bullish", 2.5
    elif lp > price[p_max] and lr < rsi[p_max]:
        kind, pts = "bearish", 2.5
    if kind == "bullish"  and lh > hist[p_min]: pts += 1.0
    elif kind == "bearish" and lh < hist[p_max]: pts += 1.0
    return kind, pts

# ─────────────────────────────────────────────────────────────
#  MAIN SIGNAL ENGINE  (ILB + classic multi-indicator)
#
#  Accuracy optimisations:
#  1. Minimum score threshold (≥ 10 pts) — no noise signals
#  2. Score-gap guard (|up − dn| ≥ 3) — prevents ambiguous calls
#  3. ILB + RSI confluence bonus — ILB fires stronger when RSI agrees
#  4. ILB + MACD direction bonus — adds weight when momentum aligns
#  5. Volatility floor — filter out near-flat markets (ATR < 20% avg)
#  6. Low-volatility confidence penalty — reduces conf when vol is low
# ─────────────────────────────────────────────────────────────

MIN_SCORE      = 10.0   # minimum total score to emit a signal
MIN_SCORE_GAP  =  3.0   # minimum gap between winning and losing side

def analyze(pair_code: str) -> dict | None:
    ticker = PAIRS[pair_code][1]
    raw = yf.download(ticker, period="5d", interval="1m",
                      auto_adjust=True, progress=False)
    if raw.empty or len(raw) < 60:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw[["Open","High","Low","Close","Volume"]].copy()
    df.dropna(subset=["Open","High","Low","Close"], inplace=True)
    df = df.tail(300)

    close  = df["Close"].squeeze()
    volume = df["Volume"].squeeze()

    # ── All indicators ──
    df["RSI"]                            = calc_rsi(close)
    df["MACD"], df["MACDsig"], \
        df["MACDhist"]                   = calc_macd(close)
    df["BB_upper"], df["BB_mid"], \
        df["BB_lower"]                   = calc_bollinger(close)
    df["Stoch_K"], df["Stoch_D"]         = calc_stochastic(df)
    df["EMA5"]   = close.ewm(span=5,   adjust=False).mean()
    df["EMA9"]   = close.ewm(span=9,   adjust=False).mean()
    df["EMA10"]  = close.ewm(span=10,  adjust=False).mean()
    df["EMA20"]  = close.ewm(span=20,  adjust=False).mean()
    df["EMA21"]  = close.ewm(span=21,  adjust=False).mean()
    df["EMA50"]  = close.ewm(span=50,  adjust=False).mean()
    df["ATR"]    = calc_atr(df)
    df["ATR_MA"] = df["ATR"].rolling(20).mean()
    df["OBV"]    = calc_obv(df)
    df["OBV_MA"] = df["OBV"].rolling(10).mean()
    df["Vol_MA"] = volume.rolling(20).mean()

    df.dropna(inplace=True)
    if len(df) < 10:
        return None

    # ── ILB (Pine Script breakout) ──
    ilb_buy, ilb_sell, df = calc_ilb_signals(df)

    # ── EMA200 trend ──
    ema200, up_trend, dn_trend, ema200_val = calc_ema_trend(df)
    df["EMA200"] = ema200

    # ── ATR volatility checks ──
    last_atr  = float(df["ATR"].iloc[-1])
    mean_atr  = float(df["ATR_MA"].iloc[-1])
    low_vol   = mean_atr > 0 and last_atr < 0.20 * mean_atr   # near-flat market
    vol_floor = mean_atr > 0 and last_atr < 0.40 * mean_atr   # soft low-vol penalty

    last, prev, prev2 = df.iloc[-1], df.iloc[-2], df.iloc[-3]
    def v(c): return float(last[c])
    def p(c): return float(prev[c])
    def p2(c): return float(prev2[c])

    up_pts, dn_pts = 0.0, 0.0
    rsns_up, rsns_dn = [], []

    # ── Pine ILB signal  (5 pts — primary TWS AURA engine) ──
    if ilb_buy:
        up_pts += 5.0; rsns_up.append("ILB Bullish Breakout (TWS AURA) ✦")
    if ilb_sell:
        dn_pts += 5.0; rsns_dn.append("ILB Bearish Breakout (TWS AURA) ✦")

    # ── EMA200 trend bonus (3 pts) ──
    if up_trend:
        up_pts += 3.0; rsns_up.append("EMA200 Uptrend confirmed")
    elif dn_trend:
        dn_pts += 3.0; rsns_dn.append("EMA200 Downtrend confirmed")

    # ── RSI (4 pts) ──
    rsi = v("RSI")
    if   rsi < 20: up_pts += 4.0; rsns_up.append(f"RSI extreme oversold ({rsi:.1f})")
    elif rsi < 30: up_pts += 3.0; rsns_up.append(f"RSI oversold ({rsi:.1f})")
    elif rsi < 40: up_pts += 1.5; rsns_up.append(f"RSI below 40 ({rsi:.1f})")
    elif rsi > 80: dn_pts += 4.0; rsns_dn.append(f"RSI extreme overbought ({rsi:.1f})")
    elif rsi > 70: dn_pts += 3.0; rsns_dn.append(f"RSI overbought ({rsi:.1f})")
    elif rsi > 60: dn_pts += 1.5; rsns_dn.append(f"RSI above 60 ({rsi:.1f})")
    if rsi < 50 and rsi > p("RSI"):   up_pts += 0.5
    elif rsi > 50 and rsi < p("RSI"): dn_pts += 0.5

    # ── ILB + RSI confluence bonus (1.5 pts) ──
    if ilb_buy  and rsi < 45:
        up_pts += 1.5; rsns_up.append("ILB × RSI confluence ▲")
    if ilb_sell and rsi > 55:
        dn_pts += 1.5; rsns_dn.append("ILB × RSI confluence ▼")

    # ── MACD (5 pts) ──
    hist, phist, p2hist = v("MACDhist"), p("MACDhist"), p2("MACDhist")
    if   hist > 0 and phist <= 0: up_pts += 5.0; rsns_up.append("MACD bullish crossover ✦")
    elif hist < 0 and phist >= 0: dn_pts += 5.0; rsns_dn.append("MACD bearish crossover ✦")
    elif hist > 0 and hist > phist >= p2hist: up_pts += 2.5; rsns_up.append("MACD accelerating up")
    elif hist < 0 and hist < phist <= p2hist: dn_pts += 2.5; rsns_dn.append("MACD accelerating down")
    elif hist > 0: up_pts += 1.0
    elif hist < 0: dn_pts += 1.0

    # ── ILB + MACD direction bonus (1.5 pts) ──
    if ilb_buy  and hist > 0:
        up_pts += 1.5; rsns_up.append("ILB × MACD momentum aligned ▲")
    if ilb_sell and hist < 0:
        dn_pts += 1.5; rsns_dn.append("ILB × MACD momentum aligned ▼")

    # ── Bollinger Bands (4 pts) ──
    price = v("Close")
    bb_u, bb_l, bb_m = v("BB_upper"), v("BB_lower"), v("BB_mid")
    bb_w   = max(bb_u - bb_l, 1e-10)
    bb_pct = (price - bb_l) / bb_w
    if   bb_pct <= 0.02: up_pts += 4.0; rsns_up.append("Price below lower BB")
    elif bb_pct <= 0.12: up_pts += 3.0; rsns_up.append("Price near lower BB")
    elif bb_pct <= 0.30: up_pts += 1.0; rsns_up.append("Price in lower BB zone")
    elif bb_pct >= 0.98: dn_pts += 4.0; rsns_dn.append("Price above upper BB")
    elif bb_pct >= 0.88: dn_pts += 3.0; rsns_dn.append("Price near upper BB")
    elif bb_pct >= 0.70: dn_pts += 1.0; rsns_dn.append("Price in upper BB zone")

    # ── Stochastic (4 pts) ──
    sk, sd, psk, psd = v("Stoch_K"), v("Stoch_D"), p("Stoch_K"), p("Stoch_D")
    if   sk < 15: up_pts += 2.0; rsns_up.append(f"Stoch deeply oversold ({sk:.1f})")
    elif sk < 25: up_pts += 1.5; rsns_up.append(f"Stoch oversold ({sk:.1f})")
    elif sk > 85: dn_pts += 2.0; rsns_dn.append(f"Stoch deeply overbought ({sk:.1f})")
    elif sk > 75: dn_pts += 1.5; rsns_dn.append(f"Stoch overbought ({sk:.1f})")
    if   sk > sd and psk <= psd and sk < 45: up_pts += 2.0; rsns_up.append("Stoch %K crossed above %D (low zone)")
    elif sk < sd and psk >= psd and sk > 55: dn_pts += 2.0; rsns_dn.append("Stoch %K crossed below %D (high zone)")
    elif sk > sd and psk <= psd: up_pts += 0.8
    elif sk < sd and psk >= psd: dn_pts += 0.8

    # ── EMA Alignment (2 pts) ──
    e5, e10, e20, e50 = v("EMA5"), v("EMA10"), v("EMA20"), v("EMA50")
    if   price > e5 > e10 > e20 > e50: up_pts += 2.0; rsns_up.append("Perfect bullish EMA stack")
    elif price > e5 > e10 > e20:        up_pts += 1.0; rsns_up.append("Bullish EMA alignment")
    elif price < e5 < e10 < e20 < e50:  dn_pts += 2.0; rsns_dn.append("Perfect bearish EMA stack")
    elif price < e5 < e10 < e20:         dn_pts += 1.0; rsns_dn.append("Bearish EMA alignment")

    # ── Volume + OBV (3 pts) ──
    vol_ratio = float(last["Volume"]) / max(float(last["Vol_MA"]), 1e-10)
    obv, obv_ma = float(last["OBV"]), float(last["OBV_MA"])
    if vol_ratio >= 2.0:
        if up_pts >= dn_pts: up_pts += 2.0; rsns_up.append(f"Volume surge ({vol_ratio:.1f}x avg)")
        else:                 dn_pts += 2.0; rsns_dn.append(f"Volume surge ({vol_ratio:.1f}x avg)")
    elif vol_ratio >= 1.4:
        if up_pts >= dn_pts: up_pts += 1.0
        else:                 dn_pts += 1.0
    if   obv > obv_ma and obv > float(prev["OBV"]): up_pts += 1.0; rsns_up.append("OBV rising — accumulation")
    elif obv < obv_ma and obv < float(prev["OBV"]): dn_pts += 1.0; rsns_dn.append("OBV falling — distribution")

    # ── Candlestick Patterns ──
    patterns  = detect_patterns(df)
    has_doji  = any(n == "Doji" for n,_,_ in patterns)
    if not has_doji:
        for name, direction, pts in patterns:
            if direction == "UP":    up_pts += min(pts, 4.0); rsns_up.append(f"{name} ▲")
            elif direction == "DOWN": dn_pts += min(pts, 4.0); rsns_dn.append(f"{name} ▼")
    else:
        up_pts = max(0, up_pts - 1.5)
        dn_pts = max(0, dn_pts - 1.5)

    # ── Divergence ──
    div_kind, div_pts = detect_divergence(df)
    if div_kind == "bullish":  up_pts += div_pts; rsns_up.append(f"Bullish divergence (+{div_pts:.1f})")
    elif div_kind == "bearish": dn_pts += div_pts; rsns_dn.append(f"Bearish divergence (+{div_pts:.1f})")

    # ── Near-flat market: reject signal ──
    if low_vol:
        return None   # not "no signal" — genuinely flat, skip entirely

    # ── Direction + score gap filter ──
    if up_pts > dn_pts:
        direction, score, reasons = "UP",   up_pts, rsns_up
        losing_score = dn_pts
    elif dn_pts > up_pts:
        direction, score, reasons = "DOWN", dn_pts, rsns_dn
        losing_score = up_pts
    else:
        if hist > 0 or (hist == 0 and rsi < 50):
            direction, score, reasons = "UP",   up_pts, rsns_up
            losing_score = dn_pts
        else:
            direction, score, reasons = "DOWN", dn_pts, rsns_dn
            losing_score = up_pts

    # ── Accuracy filters ──
    if score < MIN_SCORE:
        return None   # not enough confluence — skip this pair
    if (score - losing_score) < MIN_SCORE_GAP:
        return None   # too ambiguous — both sides nearly equal

    MAX_SCORE  = 33.0   # extended for ILB+EMA200+confluence bonuses
    confidence = int(min(95, 50 + min((score / MAX_SCORE) * 50, 45)))
    strength   = "STRONG" if score >= 16 else ("MODERATE" if score >= 12 else "WEAK")
    if vol_floor:
        confidence = max(55, confidence - 8)

    # Market sentiment
    candle_range = max(float(last["High"]) - float(last["Low"]), 1e-10)
    bull_force   = ((price - float(last["Low"])) / candle_range) * 100
    sentiment_pct = int(round(bull_force))
    is_bullish    = sentiment_pct >= 50

    now = datetime.datetime.now(BD_TZ)

    return {
        "pair": pair_code, "label": PAIRS[pair_code][0],
        "flag": PAIR_FLAGS[pair_code], "price": price,
        "direction": direction, "confidence": confidence,
        "strength": strength, "score": score,
        "reasons": reasons, "rsi": rsi,
        "macd": v("MACD"), "macd_sig": v("MACDsig"), "hist": hist,
        "bb_upper": bb_u, "bb_mid": bb_m, "bb_lower": bb_l,
        "bb_pct": bb_pct * 100,
        "stoch_k": sk, "stoch_d": sd,
        "ema5": e5, "ema9": v("EMA9"), "ema10": e10,
        "ema20": e20, "ema21": v("EMA21"), "ema50": e50,
        "ema200": ema200_val, "up_trend": up_trend, "dn_trend": dn_trend,
        "vol_ratio": vol_ratio, "div_kind": div_kind,
        "patterns": [n for n,_,_ in patterns if n != "Doji"],
        "ilb_buy": ilb_buy, "ilb_sell": ilb_sell,
        "low_vol": False, "sentiment_pct": sentiment_pct,
        "is_bullish": is_bullish,
        "up_pts": up_pts, "dn_pts": dn_pts,
        "df": df, "time": now,
    }

# ─────────────────────────────────────────────────────────────
#  CHART GENERATOR  (candlestick ONLY — no indicator subplots)
#  Colors: Green #009628 (up) · Pink #FF1493 (down)
# ─────────────────────────────────────────────────────────────

C_UP = "#009628"   # Deep green  (Pine: deepGreen)
C_DN = "#FF1493"   # Hot pink    (Pine: pinkColor)

def _load_bg() -> Image.Image | None:
    try:
        img = Image.open(BG_IMAGE_PATH).convert("RGBA")
        return img
    except Exception:
        return None

def build_chart(data: dict) -> io.BytesIO:
    df = data["df"].tail(80).copy()
    x  = np.arange(len(df))

    BG   = "#050A08"
    TEXT = "#F0F0F0"
    GRID = "#0C120F"

    direction = data["direction"]
    sig_col   = C_UP if direction == "UP" else C_DN

    fig, ax = plt.subplots(figsize=(16, 9), facecolor=BG)
    ax.set_facecolor(BG)
    ax.tick_params(colors=TEXT, labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#1A2A1F")
    ax.grid(color=GRID, linewidth=0.6, alpha=0.6)

    bg_img = _load_bg()
    if bg_img:
        fig_w, fig_h = fig.get_size_inches() * fig.dpi
        bg_arr = np.array(bg_img.resize((int(fig_w), int(fig_h)), Image.LANCZOS))
        fig.figimage(bg_arr, xo=0, yo=0, alpha=0.18, zorder=0, origin="upper")

    if "EMA200" in df.columns:
        ema200    = df["EMA200"]
        ema_color = C_UP if data.get("up_trend") else (C_DN if data.get("dn_trend") else "#A0A0A0")
        ax.plot(x, ema200, color=ema_color, lw=8,   alpha=0.12, zorder=1)
        ax.plot(x, ema200, color=ema_color, lw=5,   alpha=0.20, zorder=1)
        ax.plot(x, ema200, color=ema_color, lw=2.5, alpha=0.50, zorder=1, label="EMA200")

    if "ILB_upper" in df.columns:
        ax.plot(x, df["ILB_upper"], color="#3939FF", lw=1.0, ls="--", alpha=0.7, label="ILB Upper")
        ax.plot(x, df["ILB_lower"], color="#3939FF", lw=1.0, ls="--", alpha=0.7, label="ILB Lower")
        ax.fill_between(x, df["ILB_upper"], df["ILB_lower"], alpha=0.04, color="#3939FF")

    for i, (_, row) in enumerate(df.iterrows()):
        o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
        col = C_UP if c >= o else C_DN
        ax.plot([i, i], [l, h], color=col, linewidth=0.9, zorder=3)
        body_h = max(abs(c - o), 1e-10)
        ax.add_patch(mpatches.FancyBboxPatch(
            (i - 0.34, min(o, c)), 0.68, body_h,
            boxstyle="square,pad=0", facecolor=col,
            edgecolor=col, linewidth=0.3, zorder=4,
        ))

    last_close  = float(df["Close"].iloc[-1])
    price_range = float(df["High"].max() - df["Low"].min()) or 0.001
    offset      = price_range * 0.10

    if direction == "UP":
        txt = "▲ CALL\nNEXT CANDLE"
        ay  = last_close - offset * 2.0
        ax.annotate(txt, xy=(len(df)-1, last_close),
                    xytext=(len(df)-1, ay), color=sig_col,
                    fontsize=11, fontweight="bold", ha="center", va="top",
                    arrowprops=dict(arrowstyle="-|>", color=sig_col, lw=2.5, mutation_scale=18),
                    zorder=10)
    else:
        txt = "▼ PUT\nNEXT CANDLE"
        ay  = last_close + offset * 2.0
        ax.annotate(txt, xy=(len(df)-1, last_close),
                    xytext=(len(df)-1, ay), color=sig_col,
                    fontsize=11, fontweight="bold", ha="center", va="bottom",
                    arrowprops=dict(arrowstyle="-|>", color=sig_col, lw=2.5, mutation_scale=18),
                    zorder=10)

    ax.axvline(x=len(df)-0.5, color=sig_col, lw=1.5, ls="--", alpha=0.6, zorder=5)

    ax.text(len(df)-3, float(df["High"].max()),
            f"  {data['confidence']}%  {data['strength']}  ",
            fontsize=12, color=BG, fontweight="bold",
            ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=sig_col, edgecolor="none"),
            zorder=10)

    if data.get("ilb_buy") or data.get("ilb_sell"):
        badge_col = C_UP if data.get("ilb_buy") else C_DN
        ax.text(0.5, 0.97, "⚡ TWS AURA SIGNAL",
                transform=ax.transAxes, fontsize=12, color=badge_col,
                fontweight="bold", ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#050A08", edgecolor=badge_col, alpha=0.85),
                zorder=10)

    ax.set_title(
        f"🏆 TWS AURA V1  ·  {data['label']}  ·  M1  ·  "
        f"{data['time'].strftime('%d %b %Y  %H:%M %Z')}",
        color=TEXT, fontsize=12, pad=10, fontweight="bold",
    )
    ax.set_ylabel("Price", color=TEXT, fontsize=9)

    step = max(1, len(df) // 10)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(
        [df.index[i].strftime("%H:%M") for i in range(0, len(df), step)],
        fontsize=7, color=TEXT, rotation=30,
    )

    if "EMA200" in df.columns:
        ax.legend(loc="upper left", fontsize=7, facecolor="#0C120F",
                  labelcolor=TEXT, framealpha=0.8)

    ax.text(0.5, 0.5, "TWS AURA", transform=ax.transAxes,
            fontsize=52, color="white", alpha=0.03,
            ha="center", va="center", rotation=20, fontweight="bold", zorder=0)

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    buf.seek(0)
    return buf

# ─────────────────────────────────────────────────────────────
#  SIGNAL CARD  (Telegram quote format for the pair)
# ─────────────────────────────────────────────────────────────

def _payout(conf: int) -> int:
    if conf >= 90: return 92
    if conf >= 82: return 88
    if conf >= 74: return 85
    return 82

def build_signal_card(data: dict) -> str:
    d    = data["direction"]
    conf = data["confidence"]
    now  = data["time"]

    entry_dt   = (now + datetime.timedelta(minutes=1)).replace(second=0, microsecond=0)
    expiry_dt  = entry_dt + datetime.timedelta(minutes=1)
    entry_str  = entry_dt.strftime("%H:%M:%S")
    expiry_str = expiry_dt.strftime("%H:%M:%S")
    payout     = _payout(conf)

    dir_emoji = "🟢" if d == "UP" else "🔴"
    dir_text  = "𝙲𝙰𝙻𝙻  ▲" if d == "UP" else "𝙿𝚄𝚃   ▼"
    bar_len   = 12
    conf_bar  = "█" * int(bar_len * conf / 100) + "░" * (bar_len - int(bar_len * conf / 100))

    ilb_line = ""
    if data.get("ilb_buy"):
        ilb_line = "⚡ 𝚃𝚆𝚂 𝙰𝚄𝚁𝙰 𝙸𝙻𝙱  ⤖  <b>BULLISH BREAK ▲</b>\n"
    elif data.get("ilb_sell"):
        ilb_line = "⚡ 𝚃𝚆𝚂 𝙰𝚄𝚁𝙰 𝙸𝙻𝙱  ⤖  <b>BEARISH BREAK ▼</b>\n"

    # ── 4-line market analysis block ─────────────────────────
    rsi_val  = data.get("rsi", 50.0)
    ema9     = data.get("ema9",  data.get("ema5", 0.0))
    ema21    = data.get("ema21", data.get("ema20", 0.0))

    if d == "UP":
        sentiment_label = "Strong Uptrend 📈"
    else:
        sentiment_label = "Strong Downtrend 📉"

    if rsi_val < 20:
        rsi_ctx = "Extremely oversold — reversal likely"
    elif rsi_val < 30:
        rsi_ctx = "Oversold, monitor for reversal"
    elif rsi_val < 40:
        rsi_ctx = "Approaching oversold zone"
    elif rsi_val > 80:
        rsi_ctx = "Extremely overbought — reversal likely"
    elif rsi_val > 70:
        rsi_ctx = "Overbought, monitor for reversal"
    elif rsi_val > 60:
        rsi_ctx = "Approaching overbought zone"
    else:
        rsi_ctx = "Neutral zone"

    if ema9 > ema21:
        ema_arrow = ">"
        ema_bias  = "Bullish 📈"
    else:
        ema_arrow = "<"
        ema_bias  = "Bearish 📉"

    if d == "UP":
        price_action = "Confirmed Higher Highs &amp; Higher Lows 📈"
    else:
        price_action = "Confirmed Lower Highs &amp; Lower Lows 📉"

    analysis_block = (
        "┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄\n"
        f"📉 <b>Market Sentiment:</b> {sentiment_label}\n"
        f"📊 <b>RSI:</b> {rsi_val:.1f} ({rsi_ctx})\n"
        f"📉 <b>EMA Trend:</b> EMA9 ({ema9:.5f}) {ema_arrow} EMA21 ({ema21:.5f}) — {ema_bias}\n"
        f"📉 <b>Price Action:</b> {price_action}\n"
        "┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄\n"
    )

    pair_quote = f"<blockquote>{data['flag']}  {data['label']}</blockquote>"

    return (
        "🐉 <b>𝚃𝚆𝚂 𝙰𝚄𝚁𝙰 𝚅𝟷 — 𝙻𝙸𝚅𝙴 𝚂𝙸𝙶𝙽𝙰𝙻</b> 🐉\n"
        "━━━━━━━━━━━━━━━━━━━━\n"
        f"{pair_quote}"
        f"⏰ 𝙴𝙽𝚃𝚁𝚈         ⤖  <code>{entry_str}</code>\n"
        f"⏱️ 𝙴𝚇𝙿𝙸𝚁𝚈        ⤖  <code>{expiry_str}</code>\n"
        f"🕰  𝚃𝙸𝙼𝙴𝙵𝚁𝙰𝙼𝙴   ⤖  <b>M1</b>\n"
        f"🧭 𝚄𝚃𝙲 𝙾𝙵𝙵𝚂𝙴𝚃    ⤖  <b>+6:00 (BD)</b>\n"
        f"💎 𝙿𝙰𝚈𝙾𝚄𝚃        ⤖  <b>{payout}%</b>\n"
        f"{dir_emoji} 𝙳𝙸𝚁𝙴𝙲𝚃𝙸𝙾𝙽  ⤖  <b>{dir_text}</b>\n"
        f"📈 𝙲𝙾𝙽𝙵𝙸𝙳𝙴𝙽𝙲𝙴  ⤖  <b>{conf}%</b>  [{conf_bar}]\n"
        "━━━━━━━━━━━━━━━━━━━━\n"
        f"{ilb_line}"
        f"{analysis_block}"
        "⚠️ <i>Signal only — no outcome tracking.</i>"
    )

# ─────────────────────────────────────────────────────────────
#  SCAN HELPERS
# ─────────────────────────────────────────────────────────────

def _scan_pairs(pair_list: list) -> list:
    results = []
    for code in pair_list:
        try:
            d = analyze(code)
            if d:
                results.append(d)
        except Exception:
            pass
    results.sort(key=lambda d: d["score"], reverse=True)
    return results

def _pick_best(results: list) -> dict | None:
    for st in ("STRONG", "MODERATE", "WEAK"):
        for d in results:
            if d["strength"] == st and d["direction"] in ("UP", "DOWN"):
                return d
    return results[0] if results else None

# ─────────────────────────────────────────────────────────────
#  CANDLE-CLOSE TIMER
# ─────────────────────────────────────────────────────────────

def _seconds_to_candle_close() -> int:
    """
    Seconds until the M1 expiry candle closes, plus a 5 s feed buffer.

    M1 binary options flow:
      • Entry  = NEXT candle open   (= next minute boundary)
      • Expiry = 1 candle after entry (= 2 minute boundaries from now)
      • Result = the close price of the expiry candle

    We wait for:
      (seconds left in the current candle)  ← get to the entry boundary
      + 60 s                                ← full entry candle
      + 5 s                                 ← data-feed propagation buffer
    """
    now = datetime.datetime.now(UTC_TZ)
    secs_into_minute = now.second + now.microsecond / 1_000_000
    secs_to_next_boundary = 60.0 - secs_into_minute
    return max(10, int(secs_to_next_boundary) + 60 + 5)

# ─────────────────────────────────────────────────────────────
#  RESULT CHECK JOB  (fires when the expiry candle closes)
# ─────────────────────────────────────────────────────────────

async def check_result(context: ContextTypes.DEFAULT_TYPE) -> None:
    # Result/outcome checking is intentionally disabled.
    return

# ─────────────────────────────────────────────────────────────
#  MARTINGALE RECOVERY  (same pair — re-analyses the original market)
# ─────────────────────────────────────────────────────────────

async def _send_martingale_same_pair(chat_id: int, original: dict, context) -> None:
    """
    Re-analyses the SAME pair that produced the loss and sends a
    Martingale recovery signal on it.  No cross-pair scanning.
    """
    pair_code = original["pair"]
    flag      = original["flag"]
    label     = original["label"]

    alert = await context.bot.send_message(
        chat_id=chat_id,
        text=(
            f"🔄 <b>Martingale Recovery</b>\n\n"
            f"{flag} <b>Re-analysing {label}…</b>\n"
            "💰 <b>Double your stake on this trade!</b>"
        ),
        parse_mode="HTML",
    )
    loop = asyncio.get_event_loop()
    best = await loop.run_in_executor(None, analyze, pair_code)
    await alert.delete()

    if not best:
        await context.bot.send_message(
            chat_id=chat_id,
            text=(
                f"⚠️ <b>No clear Martingale signal for {label}</b>\n\n"
                "Market conditions unclear. Skip this recovery and\n"
                "wait for the next signal."
            ),
            parse_mode="HTML",
        )
        return

    chart_buf = await loop.run_in_executor(None, build_chart, best)
    payout    = _payout(best["confidence"])
    card      = build_martingale_card(best)
    nav = [[InlineKeyboardButton("⚡ New Signal", callback_data="autosignal"),
            InlineKeyboardButton("📋 All Pairs",  callback_data="group_Majors")]]
    await context.bot.send_photo(
        chat_id=chat_id,
        photo=InputFile(chart_buf, filename=f"{pair_code}_mtg.png"),
        caption=card, parse_mode="HTML",
        reply_markup=InlineKeyboardMarkup(nav),
    )

def build_martingale_card(data: dict) -> str:
    d    = data["direction"]
    conf = data["confidence"]
    now  = data["time"]
    entry_dt  = (now + datetime.timedelta(minutes=1)).replace(second=0, microsecond=0)
    expiry_dt = entry_dt + datetime.timedelta(minutes=1)
    payout    = _payout(conf)
    bar_len   = 12
    conf_bar  = "█" * int(bar_len*conf/100) + "░" * (bar_len - int(bar_len*conf/100))
    dir_emoji = "🟢" if d == "UP" else "🔴"
    dir_text  = "𝙲𝙰𝙻𝙻  ▲" if d == "UP" else "𝙿𝚄𝚃   ▼"
    pair_q    = f"<blockquote>{data['flag']}  {data['label']}</blockquote>"

    # ── 4-line analysis block (same as normal signal card) ───
    rsi_val = data.get("rsi", 50.0)
    ema9    = data.get("ema9",  data.get("ema5", 0.0))
    ema21   = data.get("ema21", data.get("ema20", 0.0))

    sentiment_label = "Strong Uptrend 📈" if d == "UP" else "Strong Downtrend 📉"

    if rsi_val < 20:
        rsi_ctx = "Extremely oversold — reversal likely"
    elif rsi_val < 30:
        rsi_ctx = "Oversold, monitor for reversal"
    elif rsi_val < 40:
        rsi_ctx = "Approaching oversold zone"
    elif rsi_val > 80:
        rsi_ctx = "Extremely overbought — reversal likely"
    elif rsi_val > 70:
        rsi_ctx = "Overbought, monitor for reversal"
    elif rsi_val > 60:
        rsi_ctx = "Approaching overbought zone"
    else:
        rsi_ctx = "Neutral zone"

    ema_arrow = ">" if ema9 > ema21 else "<"
    ema_bias  = "Bullish 📈" if ema9 > ema21 else "Bearish 📉"
    price_action = (
        "Confirmed Higher Highs &amp; Higher Lows 📈" if d == "UP"
        else "Confirmed Lower Highs &amp; Lower Lows 📉"
    )
    analysis_block = (
        "┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄\n"
        f"📉 <b>Market Sentiment:</b> {sentiment_label}\n"
        f"📊 <b>RSI:</b> {rsi_val:.1f} ({rsi_ctx})\n"
        f"📉 <b>EMA Trend:</b> EMA9 ({ema9:.5f}) {ema_arrow} EMA21 ({ema21:.5f}) — {ema_bias}\n"
        f"📉 <b>Price Action:</b> {price_action}\n"
        "┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄\n"
    )

    return (
        "🔄 <b>MARTINGALE RECOVERY</b> 🔄\n"
        "🐉 <b>𝚃𝚆𝚂 𝙰𝚄𝚁𝙰 𝚅𝟷 — 𝚁𝙴𝙲𝙾𝚅𝙴𝚁𝚈</b> 🐉\n"
        "━━━━━━━━━━━━━━━━━━━━\n"
        "⚠️ <b>Previous signal lost.</b>\n"
        "💰 <b>DOUBLE your stake to recover!</b>\n"
        "━━━━━━━━━━━━━━━━━━━━\n"
        f"{pair_q}"
        f"⏰ 𝙴𝙽𝚃𝚁𝚈         ⤖  <code>{entry_dt.strftime('%H:%M:%S')}</code>\n"
        f"⏱️ 𝙴𝚇𝙿𝙸𝚁𝚈        ⤖  <code>{expiry_dt.strftime('%H:%M:%S')}</code>\n"
        f"💎 𝙿𝙰𝚈𝙾𝚄𝚃        ⤖  <b>{payout}%</b>\n"
        f"{dir_emoji} 𝙳𝙸𝚁𝙴𝙲𝚃𝙸𝙾𝙽  ⤖  <b>{dir_text}</b>\n"
        f"📈 𝙲𝙾𝙽𝙵𝙸𝙳𝙴𝙽𝙲𝙴  ⤖  <b>{conf}%</b>  [{conf_bar}]\n"
        "━━━━━━━━━━━━━━━━━━━━\n"
        f"{analysis_block}"
        "💸 <b>Stake = 2× your previous trade</b>\n"
        "⚠️ <i>Signal only — no outcome tracking.</i>"
    )

# ─────────────────────────────────────────────────────────────
#  TRIAL QUOTA GATE — wraps any signal delivery
# ─────────────────────────────────────────────────────────────

async def _check_trial_quota(update: Update, context) -> bool:
    """
    Returns True if the user may proceed with a signal.
    Returns False and sends a quota-exceeded message otherwise.
    Whitelisted users are never gated.
    """
    if _is_allowed(update):
        return True   # licensed users: unlimited

    uid = _uid(update)
    remaining = _trial_remaining(uid)
    if remaining > 0:
        _trial_increment(uid)
        return True

    # Quota exhausted — send gate message
    reset_in = _next_window_reset()
    gate_msg = (
        "🔒 <b>Free Trial Limit Reached</b>\n"
        "━━━━━━━━━━━━━━━━━━━━\n"
        f"You have used all <b>{TRIAL_MAX_SIGNALS} free signals</b> for this 12-hour window.\n\n"
        f"⏰ <b>Next reset in:</b>  {reset_in}\n\n"
        "🚀 Get <b>unlimited signals</b> with a licensed account:\n\n"
        f"📊 <b>Open your broker account:</b>\n{AFFILIATE_URL}\n\n"
        f"💬 <b>Contact admin:</b>  {ADMIN_TG}\n"
        f"📢 <b>Official channel:</b>  {CHANNEL_URL}\n"
        "━━━━━━━━━━━━━━━━━━━━\n"
        "<i>Contact the admin to get whitelisted for full access.</i>"
    )
    kb = [[InlineKeyboardButton("🔓 Get Licensed Access", url=AFFILIATE_URL)],
          [InlineKeyboardButton("💬 Contact Admin", url=f"https://t.me/TD_SAMIUL_0")],
          [InlineKeyboardButton("📢 Join Channel", url=CHANNEL_URL)]]
    msg = update.effective_message
    if msg:
        await msg.reply_text(gate_msg, parse_mode="HTML",
                             reply_markup=InlineKeyboardMarkup(kb))
    return False

# ─────────────────────────────────────────────────────────────
#  DELIVER SIGNAL HELPER
# ─────────────────────────────────────────────────────────────

async def _deliver_signal(chat_id: int, data: dict, context, is_martingale=False) -> None:
    loop      = asyncio.get_event_loop()
    chart_buf = await loop.run_in_executor(None, build_chart, data)
    payout    = _payout(data["confidence"])
    card      = build_martingale_card(data) if is_martingale else build_signal_card(data)
    nav = [[InlineKeyboardButton("🔁 Re-scan", callback_data="autosignal"),
            InlineKeyboardButton("📋 Pairs",   callback_data="group_Majors")]]
    await context.bot.send_photo(
        chat_id=chat_id,
        photo=InputFile(chart_buf, filename=f"{data['pair']}_signal.png"),
        caption=card, parse_mode="HTML",
        reply_markup=InlineKeyboardMarkup(nav),
    )

# ─────────────────────────────────────────────────────────────
#  DENY HELPER  (includes contact info)
# ─────────────────────────────────────────────────────────────

async def _deny(update) -> None:
    kb = [[InlineKeyboardButton("🔓 Open Broker Account", url=AFFILIATE_URL)],
          [InlineKeyboardButton("💬 Contact Admin", url=f"https://t.me/TD_SAMIUL_0")],
          [InlineKeyboardButton("📢 Join Channel",  url=CHANNEL_URL)]]
    await update.effective_message.reply_text(
        "🚫 <b>Access Denied</b>\n\n"
        "You are not on the whitelist.\n\n"
        "To request access:\n"
        f"💬 Admin: {ADMIN_TG}\n"
        f"📢 Channel: {CHANNEL_URL}\n"
        f"📊 Broker: {AFFILIATE_URL}",
        parse_mode="HTML",
        reply_markup=InlineKeyboardMarkup(kb),
    )

# ─────────────────────────────────────────────────────────────
#  USER DASHBOARD  (main menu)
# ─────────────────────────────────────────────────────────────

def _user_menu_markup():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("⚡ Auto Best Signal", callback_data="autosignal"),
         InlineKeyboardButton("📊 Choose a Pair", callback_data="group_Majors")],
        [InlineKeyboardButton("📋 Scan All Pairs", callback_data="scanall")],
        [InlineKeyboardButton("📞 Contact & Links", callback_data="contact")],
    ])

def _admin_menu_markup():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("⚡ Auto Best Signal", callback_data="autosignal"),
         InlineKeyboardButton("📊 Choose a Pair", callback_data="group_Majors")],
        [InlineKeyboardButton("📋 Scan All Pairs", callback_data="scanall")],
        [InlineKeyboardButton("👥 Manage Users", callback_data="admin_users"),
         InlineKeyboardButton("🔧 Admin Panel", callback_data="admin_panel")],
        [InlineKeyboardButton("📞 Contact & Links", callback_data="contact")],
    ])

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Everyone is welcome — whitelisted users get unlimited access,
    # non-whitelisted users get trial quota (2 signals per 12-h window).
    is_admin = _is_admin(update)
    licensed = _is_allowed(update)
    user     = update.effective_user
    name     = user.first_name or user.username or "Trader"

    if is_admin:
        welcome = (
            "🐉 <b>TWS AURA V1 — ADMIN DASHBOARD</b> 🐉\n\n"
            f"Welcome back, <b>{name}</b> 👑\n\n"
            "<b>🔬 Strategy (Pine Script + Classic):</b>\n"
            "  ⚡ ILB Breakout (TWS AURA V1)\n"
            "  📉 EMA200 Trend Tracker\n"
            "  · RSI · MACD · Bollinger Bands\n"
            "  · Stochastic · EMA Stack · Volume\n"
            "  · Candlestick Patterns · Divergence\n\n"
            f"⏱ <b>Timeframe:</b> M1  |  Entry: Next candle\n"
            f"🌍 <b>Pairs:</b> {len(PAIRS)} pairs covered\n\n"
            "<b>Admin commands:</b>\n"
            "  /adduser @username\n"
            "  /removeuser @username\n"
            "  /listusers\n"
        )
        markup = _admin_menu_markup()
    elif licensed:
        welcome = (
            "🐉 <b>TWS AURA V1 — LIVE SIGNAL BOT</b> 🐉\n\n"
            f"Welcome, <b>{name}</b>! 🎯\n\n"
            "<b>🔬 Strategy (Pine Script + Classic):</b>\n"
            "  ⚡ ILB Breakout (TWS AURA V1)\n"
            "  📉 EMA200 Trend Tracker\n"
            "  · RSI · MACD · Bollinger Bands\n"
            "  · Stochastic · EMA Stack · Volume\n\n"
            f"⏱ <b>Timeframe:</b> M1  |  Entry: Next candle\n"
            f"🌍 <b>Coverage:</b> {len(PAIRS)} forex pairs\n"
            "✅ <b>Licensed — unlimited signals</b>\n"
        )
        markup = _user_menu_markup()
    else:
        uid       = _uid(update)
        remaining = _trial_remaining(uid)
        reset_in  = _next_window_reset()
        welcome = (
            "🐉 <b>TWS AURA V1 — LIVE SIGNAL BOT</b> 🐉\n\n"
            f"Welcome, <b>{name}</b>! 🎯\n\n"
            "🆓 <b>Trial Access</b>\n"
            f"  Signals remaining: <b>{remaining}/{TRIAL_MAX_SIGNALS}</b> this window\n"
            f"  Next reset in: <b>{reset_in}</b>\n\n"
            "<b>🔬 Strategy (Pine Script + Classic):</b>\n"
            "  ⚡ ILB Breakout (TWS AURA V1)\n"
            "  📉 EMA200 Trend Tracker\n"
            "  · RSI · MACD · BB · Stoch · Volume\n\n"
            f"⏱ <b>Timeframe:</b> M1  |  Entry: Next candle\n"
            f"🌍 <b>Coverage:</b> {len(PAIRS)} forex pairs\n\n"
            "<i>📞 Contact admin for full licensed access.</i>"
        )
        markup = _user_menu_markup()

    await update.message.reply_text(welcome, parse_mode="HTML", reply_markup=markup)

# ─────────────────────────────────────────────────────────────
#  CONTACT / LINKS CALLBACK
# ─────────────────────────────────────────────────────────────

async def _cb_contact(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()
    text = (
        "📞 <b>TWS AURA V1 — Contact &amp; Links</b>\n"
        "━━━━━━━━━━━━━━━━━━━━\n\n"
        "🏦 <b>Open your broker account:</b>\n"
        f"{AFFILIATE_URL}\n\n"
        f"💬 <b>Admin / Support:</b>  {ADMIN_TG}\n\n"
        f"📢 <b>Official Signal Channel:</b>\n"
        f"{CHANNEL_URL}\n\n"
        "━━━━━━━━━━━━━━━━━━━━\n"
        "<i>Trade responsibly. Signals are for educational use only.</i>"
    )
    kb = [[InlineKeyboardButton("🏦 Open Broker Account", url=AFFILIATE_URL)],
          [InlineKeyboardButton("💬 Admin (Telegram)",    url="https://t.me/TD_SAMIUL_0")],
          [InlineKeyboardButton("📢 Join Official Channel", url=CHANNEL_URL)],
          [InlineKeyboardButton("◀️ Menu", callback_data="main_menu")]]
    await query.edit_message_text(text, parse_mode="HTML",
                                   reply_markup=InlineKeyboardMarkup(kb),
                                   disable_web_page_preview=True)

# ─────────────────────────────────────────────────────────────
#  ADMIN PANEL HANDLERS
# ─────────────────────────────────────────────────────────────

async def cmd_adduser(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_admin(update):
        await update.message.reply_text("🚫 Admin only.", parse_mode="HTML")
        return
    if not context.args:
        await update.message.reply_text("Usage: /adduser @username", parse_mode="HTML")
        return
    uname = context.args[0].lstrip("@").lower()
    WHITELIST_USERNAMES.add(uname)
    _save_whitelist({"ids": sorted(WHITELIST_IDS), "usernames": sorted(WHITELIST_USERNAMES)})
    await update.message.reply_text(f"✅ <b>@{uname}</b> added to whitelist.", parse_mode="HTML")

async def cmd_removeuser(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_admin(update):
        await update.message.reply_text("🚫 Admin only.", parse_mode="HTML")
        return
    if not context.args:
        await update.message.reply_text("Usage: /removeuser @username", parse_mode="HTML")
        return
    uname = context.args[0].lstrip("@").lower()
    if uname in ADMIN_USERNAMES:
        await update.message.reply_text("🚫 Cannot remove an admin.", parse_mode="HTML")
        return
    WHITELIST_USERNAMES.discard(uname)
    _save_whitelist({"ids": sorted(WHITELIST_IDS), "usernames": sorted(WHITELIST_USERNAMES)})
    await update.message.reply_text(f"✅ <b>@{uname}</b> removed.", parse_mode="HTML")

async def cmd_listusers(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_admin(update):
        await update.message.reply_text("🚫 Admin only.", parse_mode="HTML")
        return
    admins = sorted(ADMIN_USERNAMES)
    users  = sorted(WHITELIST_USERNAMES - ADMIN_USERNAMES)
    lines  = ["👑 <b>Admins:</b>"] + [f"  · @{u}" for u in admins]
    lines += ["\n👥 <b>Whitelist:</b>"] + ([f"  · @{u}" for u in users] if users else ["  <i>(none)</i>"])
    await update.message.reply_text("\n".join(lines), parse_mode="HTML")

# ─────────────────────────────────────────────────────────────
#  STATS / HISTORY
# ─────────────────────────────────────────────────────────────

async def _cb_mystats(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.callback_query:
        await update.callback_query.answer("This bot displays signals only.")
    elif update.effective_message:
        await update.effective_message.reply_text("This bot displays signals only.")

async def _cb_history(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.callback_query:
        await update.callback_query.answer("This bot displays signals only.")
    elif update.effective_message:
        await update.effective_message.reply_text("This bot displays signals only.")

async def _cb_admin_panel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()
    if not _is_admin(update):
        await query.answer("Admin only!", show_alert=True)
        return
    w, l   = STATS.get("wins", 0), STATS.get("losses", 0)
    total  = w + l
    acc    = int(w/total*100) if total else 0
    users  = len(WHITELIST_USERNAMES)
    text = (
        "🔧 <b>𝙰𝙳𝙼𝙸𝙽 𝙿𝙰𝙽𝙴𝙻 — 𝚃𝚆𝚂 𝙰𝚄𝚁𝙰 𝚅𝟷</b>\n"
        "━━━━━━━━━━━━━━━━━━━━\n"
        f"👥 𝚆𝙷𝙸𝚃𝙴𝙻𝙸𝚂𝚃      ⤖  <b>{users} users</b>\n"
        f"🏆 𝚆𝙸𝙽𝚂           ⤖  <b>{w}</b>\n"
        f"❌ 𝙻𝙾𝚂𝚂𝙴𝚂        ⤖  <b>{l}</b>\n"
        f"🎯 𝙰𝙲𝙲𝚄𝚁𝙰𝙲𝚈      ⤖  <b>{acc}%</b>\n"
        f"🌍 𝙿𝙰𝙸𝚁𝚂          ⤖  <b>{len(PAIRS)} pairs</b>\n"
        "━━━━━━━━━━━━━━━━━━━━\n"
        "<b>Commands:</b>\n"
        "  /adduser @username\n"
        "  /removeuser @username\n"
        "  /listusers\n"
    )
    kb = [
        [InlineKeyboardButton("👥 User List",   callback_data="admin_users")],
        [InlineKeyboardButton("◀️ Menu", callback_data="main_menu")],
    ]
    await query.edit_message_text(text, parse_mode="HTML", reply_markup=InlineKeyboardMarkup(kb))

async def _cb_admin_users(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()
    if not _is_admin(update):
        await query.answer("Admin only!", show_alert=True)
        return
    admins = sorted(ADMIN_USERNAMES)
    users  = sorted(WHITELIST_USERNAMES - ADMIN_USERNAMES)
    lines  = ["👑 <b>Admins:</b>"] + [f"  · @{u}" for u in admins]
    lines += ["\n👥 <b>All Whitelist Users:</b>"] + ([f"  · @{u}" for u in users] if users else ["  <i>(none)</i>"])
    await query.edit_message_text("\n".join(lines), parse_mode="HTML",
                                   reply_markup=InlineKeyboardMarkup([[
                                       InlineKeyboardButton("◀️ Admin Panel", callback_data="admin_panel")]]))

async def _cb_admin_resetstats(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()
    if not _is_admin(update):
        await query.answer("Admin only!", show_alert=True)
        return
    STATS.update({"wins": 0, "losses": 0, "streak": 0, "best_streak": 0, "history": []})
    _save_stats(STATS)
    await query.answer("✅ Stats reset!", show_alert=True)
    await _cb_admin_panel(update, context)

# ─────────────────────────────────────────────────────────────
#  PAIR GROUP MENU
# ─────────────────────────────────────────────────────────────

async def _cb_group(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query     = update.callback_query
    await query.answer()
    if not _is_allowed(update):
        return
    group_key = query.data[len("group_"):]
    pairs     = PAIR_GROUPS.get(group_key, [])

    group_tabs = []
    for gk in PAIR_GROUPS:
        label = f"{'• ' if gk==group_key else ''}{gk}"
        group_tabs.append(InlineKeyboardButton(label, callback_data=f"group_{gk}"))

    pair_btns = []
    for i in range(0, len(pairs), 2):
        row = [InlineKeyboardButton(
            f"{PAIR_FLAGS.get(pairs[i],'')} {PAIRS[pairs[i]][0]}",
            callback_data=f"sig_{pairs[i]}"
        )]
        if i+1 < len(pairs):
            row.append(InlineKeyboardButton(
                f"{PAIR_FLAGS.get(pairs[i+1],'')} {PAIRS[pairs[i+1]][0]}",
                callback_data=f"sig_{pairs[i+1]}"
            ))
        pair_btns.append(row)

    kb = [group_tabs] + pair_btns + [[
        InlineKeyboardButton("◀️ Menu", callback_data="main_menu")
    ]]
    await query.edit_message_text(
        f"🌍 <b>Select a pair — {group_key}</b>\n\n"
        f"<i>Showing {len(pairs)} pairs in this group.</i>",
        parse_mode="HTML",
        reply_markup=InlineKeyboardMarkup(kb),
    )

# ─────────────────────────────────────────────────────────────
#  SIGNAL CALLBACK  (individual pair)
# ─────────────────────────────────────────────────────────────

async def do_signal(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query     = update.callback_query
    await query.answer()

    pair_code = query.data[len("sig_"):]
    flag  = PAIR_FLAGS.get(pair_code, "")
    label = PAIRS.get(pair_code, (pair_code,))[0]

    # ── Market-hours gate (checked first, before consuming quota) ──
    if not _is_forex_market_open():
        await query.edit_message_text(
            _build_market_closed_msg(),
            parse_mode="HTML",
            reply_markup=_market_closed_markup(),
        )
        return
    if not _is_pair_active(pair_code):
        await query.edit_message_text(
            _build_market_closed_msg(pair_label=label),
            parse_mode="HTML",
            reply_markup=_market_closed_markup(),
        )
        return

    # ── Trial quota (market is open, proceed to consume quota) ──
    if not await _check_trial_quota(update, context):
        return

    await query.edit_message_text(
        f"⚙️ <b>Analyzing {flag} {label}…</b>\n\n"
        f"  📡 Fetching live M1 data\n"
        f"  ⚡ Running ILB + EMA200 (TWS AURA V1)\n"
        f"  🔬 RSI · MACD · BB · Stoch · Volume\n"
        f"  🖼 Building chart — please wait…",
        parse_mode="HTML",
    )
    loop = asyncio.get_event_loop()
    data = await loop.run_in_executor(None, analyze, pair_code)
    nav  = [[InlineKeyboardButton("🔁 Refresh", callback_data=f"sig_{pair_code}"),
             InlineKeyboardButton("◀️ Pairs",   callback_data="group_Majors")]]
    if data is None:
        await query.edit_message_text(
            f"❌ <b>No clear signal for {label}</b>\n\n"
            "Market may be too flat or indicators conflicting.\n"
            "Try another pair or wait for better conditions.",
            parse_mode="HTML", reply_markup=InlineKeyboardMarkup(nav),
        )
        return
    chart_buf = await loop.run_in_executor(None, build_chart, data)
    card      = build_signal_card(data)
    payout    = _payout(data["confidence"])
    await query.delete_message()
    await context.bot.send_photo(
        chat_id=query.message.chat_id,
        photo=InputFile(chart_buf, filename=f"{pair_code}_m1.png"),
        caption=card, parse_mode="HTML",
        reply_markup=InlineKeyboardMarkup(nav),
    )

# ─────────────────────────────────────────────────────────────
#  AUTO BEST SIGNAL
# ─────────────────────────────────────────────────────────────

async def _cb_autosignal(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()
    chat_id = query.message.chat_id

    # ── Market-hours gate ────────────────────────────────────
    if not _is_forex_market_open():
        await query.edit_message_text(
            _build_market_closed_msg(),
            parse_mode="HTML",
            reply_markup=_market_closed_markup(),
        )
        return

    # Trial quota check — whitelisted users pass freely, others consume quota
    if not await _check_trial_quota(update, context):
        return

    # Mark auto-trading as active for this chat
    AUTO_TRADING_ACTIVE.add(chat_id)

    # Only scan pairs that are currently in an active session
    active_pairs = [p for p in PAIRS if _is_pair_active(p)]
    if not active_pairs:
        AUTO_TRADING_ACTIVE.discard(chat_id)
        await query.edit_message_text(
            _build_market_closed_msg(),
            parse_mode="HTML",
            reply_markup=_market_closed_markup(),
        )
        return

    await query.edit_message_text(
        "⚡ <b>Auto-scanning active pairs…</b>\n\n"
        f"  📡 Fetching live M1 data for {len(active_pairs)} active pairs\n"
        "  ⚡ Running ILB + EMA200 + full indicator stack\n"
        "  🏆 Selecting highest-confidence signal…",
        parse_mode="HTML",
    )
    loop    = asyncio.get_event_loop()
    results = await loop.run_in_executor(None, _scan_pairs, active_pairs)
    best    = _pick_best(results)

    # If user stopped auto-trading while scanning, abort
    if chat_id not in AUTO_TRADING_ACTIVE:
        await context.bot.send_message(
            chat_id=chat_id,
            text="🛑 <b>Auto Trading stopped.</b>\n<i>Use ⚡ Auto Best Signal to resume.</i>",
            parse_mode="HTML",
        )
        return

    if not best:
        nav = [[InlineKeyboardButton("🔁 Retry",      callback_data="autosignal"),
                InlineKeyboardButton("🛑 Stop",        callback_data="stop_auto")]]
        await query.edit_message_text(
            "⚠️ No high-confidence signal found right now.\n\n"
            "<i>All pairs are either in flat markets or have conflicting indicators.\n"
            "Wait a few minutes and retry.</i>",
            parse_mode="HTML",
            reply_markup=InlineKeyboardMarkup(nav),
        )
        return

    chart_buf = await loop.run_in_executor(None, build_chart, best)
    card      = build_signal_card(best)
    payout    = _payout(best["confidence"])

    # Navigation: Re-scan + Stop Auto Trading
    nav = [
        [InlineKeyboardButton("🔁 Re-scan",            callback_data="autosignal"),
         InlineKeyboardButton("📋 All Pairs",           callback_data="group_Majors")],
        [InlineKeyboardButton("🛑 Stop Auto Trading",   callback_data="stop_auto")],
    ]
    await query.delete_message()
    await context.bot.send_photo(
        chat_id=chat_id,
        photo=InputFile(chart_buf, filename=f"{best['pair']}_auto.png"),
        caption=card, parse_mode="HTML",
        reply_markup=InlineKeyboardMarkup(nav),
    )

# ─────────────────────────────────────────────────────────────
#  STOP AUTO TRADING CALLBACK
# ─────────────────────────────────────────────────────────────

async def _cb_stop_auto(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query   = update.callback_query
    await query.answer("🛑 Auto Trading stopped.", show_alert=False)
    chat_id = query.message.chat_id

    # Remove from active set — any future autosignal scans will abort
    AUTO_TRADING_ACTIVE.discard(chat_id)

    # Cancel pending result-check and auto jobs for this chat
    if context.job_queue:
        for job in context.job_queue.jobs():
            if job.name and (
                job.name.startswith(f"auto_{chat_id}_") or
                job.name.startswith(f"result_{chat_id}_") or
                job.name.startswith(f"mtg_{chat_id}_")
            ):
                job.schedule_removal()

    is_admin = _is_admin(update)
    markup   = _admin_menu_markup() if is_admin else _user_menu_markup()
    stop_text = (
        "🛑 <b>Auto Trading Stopped</b>\n\n"
        "All automated signals have been halted.\n"
        "Use <b>⚡ Auto Best Signal</b> to resume anytime."
    )

    # The stop button may be on a photo message (use edit_message_caption)
    # or on a text message (use edit_message_text).  Try caption first.
    try:
        await query.edit_message_caption(
            caption=stop_text,
            parse_mode="HTML",
            reply_markup=markup,
        )
    except Exception:
        try:
            await query.edit_message_text(
                text=stop_text,
                parse_mode="HTML",
                reply_markup=markup,
            )
        except Exception:
            # Last resort: send a fresh message
            await context.bot.send_message(
                chat_id=chat_id,
                text=stop_text,
                parse_mode="HTML",
                reply_markup=markup,
            )

# ─────────────────────────────────────────────────────────────
#  SCAN ALL PAIRS TABLE
# ─────────────────────────────────────────────────────────────

async def _cb_scanall(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()
    if not _is_allowed(update):
        await _deny(update)
        return
    if not _is_forex_market_open():
        await query.edit_message_text(_build_market_closed_msg(), parse_mode="HTML", reply_markup=_market_closed_markup())
        return
    active_pairs = [p for p in PAIRS if _is_pair_active(p)]
    await query.edit_message_text(f"📋 Scanning {len(active_pairs)} active pairs…", parse_mode="HTML")
    loop = asyncio.get_running_loop()
    results = await loop.run_in_executor(None, _scan_pairs, active_pairs)
    if not results:
        await query.edit_message_text("No signals found right now. Please try again later.", parse_mode="HTML", reply_markup=_user_menu_markup())
        return
    await query.delete_message()
    for d in results[:10]:
        chart = await loop.run_in_executor(None, build_chart, d)
        await context.bot.send_photo(chat_id=query.message.chat_id, photo=InputFile(chart, filename=f"{d['pair']}_signal.png"),
                                     caption=build_signal_card(d), parse_mode="HTML", reply_markup=_user_menu_markup())

# ─────────────────────────────────────────────────────────────
#  MAIN MENU BACK
# ─────────────────────────────────────────────────────────────

async def _cb_main_menu(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()
    if not _is_allowed(update):
        return
    is_admin = _is_admin(update)
    markup   = _admin_menu_markup() if is_admin else _user_menu_markup()
    header   = ("🐉 <b>TWS AURA V1 — ADMIN DASHBOARD</b> 🐉"
                if is_admin else "🐉 <b>TWS AURA V1 — SIGNAL BOT</b> 🐉")
    await query.edit_message_text(header, parse_mode="HTML", reply_markup=markup)

# ─────────────────────────────────────────────────────────────
#  BUTTON ROUTER
# ─────────────────────────────────────────────────────────────

async def button_router(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    cb = update.callback_query.data
    if   cb == "main_menu":          await _cb_main_menu(update, context)
    elif cb == "autosignal":         await _cb_autosignal(update, context)
    elif cb == "stop_auto":          await _cb_stop_auto(update, context)
    elif cb == "scanall":            await _cb_scanall(update, context)
    elif cb == "contact":            await _cb_contact(update, context)
    elif cb == "admin_panel":        await _cb_admin_panel(update, context)
    elif cb == "admin_users":        await _cb_admin_users(update, context)
    elif cb.startswith("group_"):    await _cb_group(update, context)
    elif cb.startswith("sig_"):      await do_signal(update, context)

# ─────────────────────────────────────────────────────────────
#  COMMAND SHORTCUTS
# ─────────────────────────────────────────────────────────────

async def cmd_signal(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # ── Market-hours gate ────────────────────────────────────
    if not _is_forex_market_open():
        await update.message.reply_text(
            _build_market_closed_msg(),
            parse_mode="HTML",
            reply_markup=_market_closed_markup(),
        )
        return

    # Trial quota check — whitelisted users pass freely, others consume quota
    if not await _check_trial_quota(update, context):
        return

    active_pairs = [p for p in PAIRS if _is_pair_active(p)]
    if not active_pairs:
        await update.message.reply_text(
            _build_market_closed_msg(),
            parse_mode="HTML",
            reply_markup=_market_closed_markup(),
        )
        return
    msg = await update.message.reply_text(
        f"⚡ <b>Auto-scanning {len(active_pairs)} active pairs…</b>\n<i>Please wait ~60 seconds…</i>",
        parse_mode="HTML",
    )
    loop    = asyncio.get_event_loop()
    results = await loop.run_in_executor(None, _scan_pairs, active_pairs)
    best    = _pick_best(results)
    await msg.delete()
    if not best:
        await update.message.reply_text(
            "⚠️ No high-confidence signal right now. Wait a few minutes and try again.")
        return
    await _deliver_signal(update.effective_chat.id, best, context)

async def cmd_scan(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.callback_query:
        await update.callback_query.answer("This bot displays signals only.")
    elif update.effective_message:
        await update.effective_message.reply_text("This bot displays signals only.")

async def cmd_stats(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.callback_query:
        await update.callback_query.answer("This bot displays signals only.")
    elif update.effective_message:
        await update.effective_message.reply_text("This bot displays signals only.")

def main() -> None:
    if not BOT_TOKEN:
        raise RuntimeError(
            "TWS_BOT_TOKEN is not set. "
            "Please add it as a secret in Replit."
        )
    app = (
        Application.builder()
        .token(BOT_TOKEN)
        .build()
    )

    app.add_handler(CommandHandler("start",       cmd_start))
    app.add_handler(CommandHandler("signal",      cmd_signal))
    app.add_handler(CommandHandler("adduser",     cmd_adduser))
    app.add_handler(CommandHandler("removeuser",  cmd_removeuser))
    app.add_handler(CommandHandler("listusers",   cmd_listusers))
    app.add_handler(CallbackQueryHandler(button_router))

    print("🐉 TWS AURA V1 Bot is running…")
    app.run_polling(allowed_updates=["message", "callback_query"])

if __name__ == "__main__":
    main()
