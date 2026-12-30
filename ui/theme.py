"""Dark futuristic CV theme (CSS) + RTL helpers for Arabic text blocks."""
from __future__ import annotations

import html
import re

from config.settings import PALETTE

_ARABIC = re.compile(r"[؀-ۿ]")

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Cairo:wght@400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

:root {{
  --bg: {PALETTE['bg']}; --card: {PALETTE['card']}; --card2: {PALETTE['card_2']};
  --border: {PALETTE['border']}; --blue: {PALETTE['blue']}; --sky: {PALETTE['sky']};
  --violet: {PALETTE['violet']}; --purple: {PALETTE['purple']}; --emerald: {PALETTE['emerald']};
  --rose: {PALETTE['rose']}; --amber: {PALETTE['amber']}; --text: {PALETTE['text']}; --muted: {PALETTE['muted']};
}}
html, body, [data-testid="stAppViewContainer"], .stApp {{
  background: radial-gradient(1200px 600px at 10% -10%, rgba(139,92,246,0.10), transparent 60%),
              radial-gradient(1000px 500px at 110% 10%, rgba(56,189,248,0.08), transparent 60%),
              var(--bg) !important;
  color: var(--text); font-family: 'Inter', 'Cairo', system-ui, sans-serif;
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #0D1322 0%, #0B0F19 100%); border-right: 1px solid var(--border); }}
.block-container {{ padding-top: 1.2rem; max-width: 1500px; }}
h1, h2, h3, h4 {{ color: var(--text); letter-spacing: -0.01em; }}

/* Brand */
.w-brand {{ font-weight: 800; font-size: 1.55rem; background: linear-gradient(90deg, #A855F7, #38BDF8);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; line-height: 1.1; }}
.w-brand-sub {{ color: var(--muted); font-size: .78rem; margin-top: 2px; }}
.w-hero {{ background: linear-gradient(135deg, rgba(168,85,247,.16), rgba(56,189,248,.10));
  border: 1px solid rgba(139,92,246,.35); border-radius: 18px; padding: 18px 22px; margin-bottom: 14px;
  box-shadow: 0 0 40px rgba(139,92,246,.10) inset; }}
.w-title {{ font-size: 2.1rem; font-weight: 800; margin: 0; background: linear-gradient(90deg, #A855F7, #38BDF8);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
.w-subtitle {{ color: var(--muted); margin-top: 4px; font-size: .95rem; }}
.w-chip {{ display:inline-block; padding: 3px 10px; border-radius: 999px; font-size: .72rem; font-weight: 600;
  border: 1px solid var(--border); background: rgba(19,25,43,.8); color: var(--muted); margin-right: 6px; }}
.w-chip.live {{ color: var(--emerald); border-color: rgba(16,185,129,.4); }}

/* Cards */
.w-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 14px 16px;
  box-shadow: 0 1px 0 rgba(255,255,255,0.03) inset, 0 10px 30px rgba(0,0,0,.25); }}
.w-card.glow {{ border-color: rgba(59,130,246,.45); box-shadow: 0 0 0 1px rgba(139,92,246,.18), 0 0 30px rgba(59,130,246,.12); }}
.w-kpi {{ background: linear-gradient(180deg, var(--card2), var(--card)); border: 1px solid var(--border);
  border-radius: 16px; padding: 14px 16px; position: relative; overflow: hidden; min-height: 104px; }}
.w-kpi:before {{ content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px;
  background: linear-gradient(180deg, #A855F7, #38BDF8); }}
.w-kpi .lbl {{ color: var(--muted); font-size: .74rem; text-transform: uppercase; letter-spacing: .06em; font-weight: 600; }}
.w-kpi .lbl-ar {{ color: var(--muted); font-size: .74rem; font-family: 'Cairo'; direction: rtl; float: right; }}
.w-kpi .val.small {{ font-size: 1.25rem !important; word-break: break-all; }}
.w-kpi .val {{ font-size: 1.75rem; font-weight: 800; color: var(--text); margin-top: 6px; font-family: 'Inter'; }}
.w-kpi .sub {{ color: var(--muted); font-size: .76rem; }}
.w-kpi.alert .val {{ color: var(--rose); }}

/* Summary banner */
.w-summary {{ background: var(--card); border: 1px solid rgba(139,92,246,.35); border-radius: 16px; padding: 16px 18px; }}
.w-summary h4 {{ margin: 0 0 6px 0; font-size: .95rem; color: #C4B5FD; }}
.w-summary p {{ margin: 0; color: var(--text); line-height: 1.6; font-size: .92rem; }}

/* Event timeline */
.w-event {{ background: var(--card); border: 1px solid var(--border); border-left: 3px solid var(--sky);
  border-radius: 12px; padding: 10px 12px; margin-bottom: 4px; }}
.w-event.anom {{ border-color: rgba(244,63,94,.55); box-shadow: 0 0 18px rgba(244,63,94,.12); }}
.w-event .head {{ display:flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
.w-ts {{ font-family: 'JetBrains Mono', monospace; font-size: .78rem; color: var(--sky);
  background: rgba(56,189,248,.10); border: 1px solid rgba(56,189,248,.3); padding: 1px 8px; border-radius: 999px; }}
.w-badge {{ font-size: .68rem; font-weight: 700; letter-spacing: .04em; padding: 2px 8px; border-radius: 999px;
  color: #0B0F19; }}
.w-obj {{ font-family: 'JetBrains Mono', monospace; font-size: .78rem; color: var(--text); }}
.w-conf {{ font-size: .72rem; color: var(--emerald); border: 1px solid rgba(16,185,129,.35); padding: 1px 7px; border-radius: 999px; }}
.w-anom {{ font-size: .72rem; color: #fff; background: var(--rose); padding: 1px 7px; border-radius: 999px; }}
.w-event .en {{ color: var(--text); font-size: .86rem; margin-top: 6px; }}
.w-ar, .w-event .ar {{ direction: rtl; text-align: right; font-family: 'Cairo', sans-serif; color: #CBD5E1; font-size: .9rem; line-height: 1.7; }}
.w-event .ar {{ margin-top: 3px; }}

/* AI response matrix */
.w-answer {{ background: linear-gradient(180deg, #151C31, #11172A); border: 1px solid rgba(59,130,246,.45);
  border-radius: 18px; padding: 18px; box-shadow: 0 0 40px rgba(59,130,246,.10); }}
.w-answer .q {{ color: var(--muted); font-size: .82rem; margin-bottom: 8px; }}
.w-answer .a {{ font-size: 1.02rem; line-height: 1.7; color: var(--text); white-space: pre-wrap; }}
.w-pills {{ display:flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }}
.w-pill {{ font-size: .78rem; padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border);
  background: rgba(11,15,25,.6); color: var(--text); }}
.w-pill b {{ color: var(--muted); font-weight: 600; margin-right: 4px; }}
.w-pill.time {{ border-color: rgba(56,189,248,.45); }}
.w-pill.loc {{ border-color: rgba(139,92,246,.45); }}
.w-pill.conf {{ border-color: rgba(16,185,129,.5); color: #6EE7B7; }}
.w-pill.engine {{ border-color: rgba(168,85,247,.5); color: #D8B4FE; }}
.w-trace {{ font-family: 'JetBrains Mono', monospace; font-size: .74rem; color: var(--muted); margin-top: 10px;
  border-top: 1px dashed var(--border); padding-top: 8px; }}
.w-trace div {{ padding: 1px 0; }}
.w-history {{ border-left: 2px solid var(--border); padding-left: 10px; margin: 8px 0; color: var(--muted); font-size: .85rem; }}

.w-section {{ font-weight: 700; font-size: 1.02rem; margin: 6px 0 8px 0; color: var(--text); }}
.w-section span.ar {{ font-family: 'Cairo'; color: var(--muted); font-weight: 600; margin-left: 8px; }}
.w-muted {{ color: var(--muted); font-size: .82rem; }}

/* Streamlit widgets */
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; border-bottom: 1px solid var(--border); }}
.stTabs [data-baseweb="tab"] {{ background: var(--card); border: 1px solid var(--border); border-bottom: none;
  border-radius: 12px 12px 0 0; padding: 8px 14px; color: var(--muted); }}
.stTabs [aria-selected="true"] {{ color: var(--text) !important; background: linear-gradient(180deg, rgba(139,92,246,.25), var(--card));
  border-color: rgba(139,92,246,.5); }}
.stButton > button, .stDownloadButton > button {{ background: var(--card); border: 1px solid var(--border); color: var(--text);
  border-radius: 12px; transition: all .15s ease; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: var(--violet); color: #fff; box-shadow: 0 0 14px rgba(139,92,246,.25); }}
.stButton > button[kind="primary"] {{ background: linear-gradient(90deg, #7C3AED, #2563EB); border: none; color: #fff; font-weight: 700; }}
[data-testid="stTextInput"] input {{ background: #0F1525; border: 1px solid rgba(59,130,246,.45); border-radius: 12px;
  color: var(--text); font-family: 'Inter', 'Cairo', sans-serif; font-size: 1rem; padding: 12px 14px; }}
[data-testid="stExpander"] {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; }}
[data-testid="stDataFrame"] {{ border: 1px solid var(--border); border-radius: 12px; }}
div[data-testid="stMetric"] {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 8px 12px; }}
</style>
"""


def inject_theme() -> None:
    import streamlit as st

    st.markdown(CSS, unsafe_allow_html=True)


def is_arabic(text: str) -> bool:
    return bool(_ARABIC.search(text or ""))


def esc(text) -> str:
    return html.escape(str(text if text is not None else ""))


def rtl(text: str, cls: str = "w-ar", tag: str = "div") -> str:
    """Wrap Arabic text in an RTL block (direction: rtl; text-align: right)."""
    return f'<{tag} class="{cls}" dir="rtl">{esc(text)}</{tag}>'


def auto_dir(text: str, cls: str = "") -> str:
    """Block that switches to RTL automatically when the text is Arabic."""
    if is_arabic(text):
        return f'<div class="{cls} w-ar" dir="rtl" style="direction:rtl;text-align:right;">{esc(text)}</div>'
    return f'<div class="{cls}">{esc(text)}</div>'
