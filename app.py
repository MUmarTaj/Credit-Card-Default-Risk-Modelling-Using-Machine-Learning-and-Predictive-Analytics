# Runs the Streamlit dashboard.
# Displays customer data, predictions and evaluation results.

"""Streamlit dashboard for the credit default study."""

from __future__ import annotations

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from src.config import (
    DB_PATH,
    EDU_LABELS,
    HISTORY_MONTHS,
    MAR_LABELS,
    MODEL_LABELS,
    MODEL_PATH,
    SEX_LABELS,
)
from src.database import connect, insert_manual, meta_dict, now_uk, read_sql
from src.features import add_features
from src.modeling import risk_tier, score_features

# ---------------------------------------------------------------------------
# Palette and labels

# Define the colours used throughout the dashboard to keep its design consistent.
INK = "#1e1a20"
MUTED = "#6c6570"
LINE = "#e2dde3"
GRID = "#ebe7ea"
PAPER = "#f6f4f1"
CARD = "#ffffff"
FONT = "IBM Plex Sans, sans-serif"
SERIF = "Newsreader, Georgia, serif"
# Brand and neutral data series: never carry a good/bad meaning.
BRAND = "#4a2545"
MID = "#8a6585"
STEEL = "#b9a7b8"
# Risk scale: used only where a value means lower or higher default risk.
LOW = "#6a8f6b"
MED = "#c99a3b"
HIGH = "#c8553d"
	# Give technical feature names simple labels that users can understand in charts and tables
FEATURE_TITLES = {
    "log_limit": "Log credit limit",
    "pay_1": "Status, most recent month",
    "pay_2": "Status, 1 month earlier",
    "pay_3": "Status, 2 months earlier",
    "pay_4": "Status, 3 months earlier",
    "pay_5": "Status, 4 months earlier",
    "pay_6": "Status, 5 months earlier",
    "late_count": "Late months",
    "max_delay": "Worst status",
    "mean_pay_status": "Average status",
    "util_recent": "Recent utilisation",
    "util_mean": "Average utilisation",
    "util_max": "Peak utilisation",
    "pay_ratio_recent": "Recorded payment relative to the same-month statement amount",
    "pay_ratio_mean": "Average recorded payment relative to the same-month statement amount",
    "bill_trend": "Bill change over six months",
    "payment_trend": "Payment change over six months",
}
# Define readable names for the training, validation, test and fictional customer data splits.
SPLIT_LABELS = {
    "train_fit": "Training fit",
    "validation": "Validation",
    "test": "Held-out test",
    "manual": "Fictional case",
}
# Convert repayment status numbers into understandable payment descriptions.
PAY_LABELS = {
    -2: "−2  No consumption",
    -1: "−1  Paid in full",
    0: "0  Revolving",
    1: "1  One month late",
    2: "2  Two months late",
    3: "3  Three months late",
    4: "4  Four months late",
    5: "5  Five months late",
    6: "6  Six months late",
    7: "7  Seven months late",
    8: "8  Eight months late",
}
# Define the colours used to display Low, Medium and High risk categories.
TIER_STYLE = {
    "High": {"fg": "#a8432f", "soft": "#f6e1da"},
    "Medium": {"fg": "#8a6418", "soft": "#f5ead2"},
    "Low": {"fg": "#4f7350", "soft": "#e3ece2"},
}
# Explain that risk categories are based on the project threshold, not official credit ratings.
TIER_NOTE = (
    "Low, Medium and High are categories based on the selected threshold. "
    "They are not official credit ratings or lending recommendations."
)
# Store example customer profiles that users can select on the Score a Profile page.
PRESETS = {
    "Keeps up": {
        "limit_bal": 200000,
        "age": 34,
        "sex_label": "Female",
        "edu_label": "University",
        "mar_label": "Single",
        "pay_1": 0,
        "bill_amt1": 42000,
        "pay_amt1": 42000,
        "earlier_same": True,
    },
    "Falling behind": {
        "limit_bal": 80000,
        "age": 29,
        "sex_label": "Male",
        "edu_label": "Graduate school",
        "mar_label": "Married",
        "pay_1": 2,
        "pay_2": 2,
        "pay_3": 1,
        "pay_4": 0,
        "pay_5": 0,
        "pay_6": 0,
        "bill_amt1": 76000,
        "bill_amt2": 74000,
        "bill_amt3": 70000,
        "bill_amt4": 68000,
        "bill_amt5": 50000,
        "bill_amt6": 42000,
        "pay_amt1": 2000,
        "pay_amt2": 2000,
        "pay_amt3": 1500,
        "pay_amt4": 3000,
        "pay_amt5": 3000,
        "pay_amt6": 4000,
        "earlier_same": False,
    },
    "Paid in full": {
        "limit_bal": 360000,
        "age": 41,
        "sex_label": "Female",
        "edu_label": "Graduate school",
        "mar_label": "Married",
        "pay_1": -1,
        "bill_amt1": 12000,
        "pay_amt1": 15000,
        "earlier_same": True,
    },
}

# ---------------------------------------------------------------------------
# Styling

# Store the CSS styling that controls the dashboard layout, colours, headings and cards.
CSS = f"""
<style>
:root {{
  --ink: {INK}; --muted: {MUTED}; --line: {LINE}; --paper: {PAPER}; --card: {CARD};
  --brand: {BRAND}; --high: {HIGH};
  --serif: "Newsreader", Georgia, serif;
  --mono: "IBM Plex Mono", ui-monospace, monospace;
}}
[data-testid="stMainBlockContainer"], .block-container {{
  max-width: 1120px; padding-top: 4.2rem; padding-bottom: 3rem;
}}
[data-testid="stDecoration"] {{ display: none; }}
header[data-testid="stHeader"] {{
  background: rgba(246, 244, 241, 0.92);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--line);
}}
h1, h2, h3, h4 {{ letter-spacing: -0.01em; }}
p, li {{ line-height: 1.6; }}

/* masthead + page heads */
.mast {{
  display: flex; justify-content: space-between; align-items: baseline; gap: 1rem;
  font-family: var(--mono); font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase;
  color: var(--muted); padding-bottom: 0.6rem; border-bottom: 1px solid var(--ink); margin-bottom: 2.2rem;
  flex-wrap: wrap;
}}
.mast b {{ color: var(--ink); font-weight: 500; }}
.mast .flag {{ color: var(--high); }}
.kicker {{
  font-family: var(--mono); font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase;
  color: var(--brand); margin-bottom: 0.35rem;
}}
.page-title {{
  font-family: var(--serif); font-weight: 500; font-size: clamp(2.1rem, 4vw, 2.9rem);
  line-height: 1.08; letter-spacing: -0.02em; color: var(--ink); margin: 0 0 0.6rem;
}}
.lede {{ font-size: 1.06rem; color: #3b3d42; max-width: 46rem; margin-bottom: 1.8rem; line-height: 1.55; }}
.notice {{
  display: flex; gap: 0.75rem; align-items: baseline; font-size: 0.86rem; color: var(--muted);
  max-width: 50rem; margin: -0.6rem 0 2rem;
}}
.notice .tag {{
  flex: none; font-family: var(--mono); font-size: 0.66rem; letter-spacing: 0.08em; text-transform: uppercase;
  color: var(--high); border: 1px solid currentColor; border-radius: 3px; padding: 0.1rem 0.4rem;
}}

/* section headings */
.section {{ border-top: 1px solid var(--line); margin: 2.4rem 0 0.9rem; padding-top: 0.9rem; }}
.section h3 {{
  font-family: var(--serif); font-weight: 500; font-size: 1.45rem; margin: 0; padding: 0; color: var(--ink);
}}
.section .num {{ font-family: var(--mono); font-size: 0.72rem; color: var(--muted); letter-spacing: 0.08em; margin-right: 0.6rem; }}
.section p {{ color: var(--muted); font-size: 0.9rem; margin: 0.3rem 0 0; max-width: 44rem; }}

/* stat strip */
.stats {{
  display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  border-top: 1px solid var(--ink); border-bottom: 1px solid var(--line); margin-bottom: 0.4rem;
}}
.stat {{ padding: 0.95rem 1.1rem 1rem 0; }}
.stat + .stat {{ border-left: 1px solid var(--line); padding-left: 1.1rem; }}
.stat .label {{ font-size: 0.76rem; color: var(--muted); letter-spacing: 0.02em; }}
.stat .value {{
  font-family: var(--serif); font-size: 2.3rem; line-height: 1.1; font-weight: 500; color: var(--ink);
  font-variant-numeric: tabular-nums lining-nums; margin-top: 0.2rem;
}}
.stats.small .value {{ font-size: 1.35rem; font-family: inherit; font-weight: 500; }}
.stat .note {{ font-size: 0.76rem; color: var(--muted); margin-top: 0.15rem; }}
.spec {{
  display: flex; flex-wrap: wrap; gap: 0.4rem 2rem; font-size: 0.86rem; color: var(--muted);
  padding: 0.7rem 0 0; margin-bottom: 1rem;
}}
.spec b {{ color: var(--ink); font-weight: 500; font-variant-numeric: tabular-nums; }}

/* split bar */
.split {{ display: flex; height: 2.4rem; border-radius: 4px; overflow: hidden; font-size: 0.78rem; margin: 0.4rem 0 0.4rem; }}
.split div {{ display: flex; align-items: center; padding: 0 0.7rem; color: #fff; }}
.split-legend {{ font-size: 0.84rem; color: var(--muted); margin-top: 0.8rem; }}
.split-legend div {{ padding: 0.35rem 0; border-bottom: 1px solid var(--line); }}
.split-legend i {{ display: inline-block; width: 0.6rem; height: 0.6rem; border-radius: 2px; margin-right: 0.55rem; }}
.split-legend b {{ color: var(--ink); font-weight: 500; margin-right: 0.35rem; }}

/* score card */
.score {{ background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 1.3rem 1.4rem 1.2rem; }}
.score .top {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 0.75rem; font-size: 0.82rem; color: var(--muted); }}
.score .pill {{
  flex: none; white-space: nowrap;
  font-family: var(--mono); font-size: 0.7rem; letter-spacing: 0.08em; text-transform: uppercase;
  padding: 0.2rem 0.55rem; border-radius: 99px;
}}
.score .big {{
  font-family: var(--serif); font-size: 3.6rem; font-weight: 500; line-height: 1; margin: 0.55rem 0 1.1rem;
  font-variant-numeric: tabular-nums lining-nums; color: var(--ink); margin-bottom: 2.1rem;
}}
.cmp {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; margin-bottom: 0.8rem; }}
.cmp th {{ text-align: left; font-weight: 500; font-size: 0.76rem; color: var(--muted); padding: 0 0 0.45rem; border-bottom: 1px solid var(--ink); }}
.cmp, .cmp tr, .cmp th, .cmp td {{ border-left: none !important; border-right: none !important; border-top: none !important; background: transparent !important; }}
.cmp td {{ padding: 0.55rem 0; border-bottom: 1px solid var(--line) !important; vertical-align: top; }}
.cmp th {{ border-bottom: 1px solid var(--ink) !important; }}
.month-label {{ font-family: var(--mono); font-size: 0.78rem; color: var(--muted); }}
.cmp td:first-child {{ color: #3b3d42; padding-right: 1rem; }}
.cmp td + td, .cmp th + th {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; padding-left: 1rem; }}
.cmp td:nth-child(2) {{ color: var(--ink); font-weight: 500; }}
.score .big span {{ font-size: 1.7rem; color: var(--muted); margin-left: 0.15rem; }}
.track {{ position: relative; height: 8px; background: #ebe6ea; border-radius: 99px; }}
.track .fill {{ position: absolute; inset: 0 auto 0 0; border-radius: 99px; }}
.track .thr {{ position: absolute; top: -6px; bottom: -6px; width: 2px; background: var(--ink); }}
.track .thr span {{
  position: absolute; top: -1.35rem; left: 50%; transform: translateX(-50%); white-space: nowrap;
  font-family: var(--mono); font-size: 0.66rem; color: var(--ink);
}}
.axis {{ display: flex; justify-content: space-between; font-family: var(--mono); font-size: 0.66rem; color: var(--muted); margin-top: 0.45rem; }}
.score p {{ font-size: 0.9rem; color: #3b3d42; margin: 1rem 0 0; }}

/* hypotheses */
.hyp {{ display: grid; grid-template-columns: 2.6rem 1fr; gap: 0.4rem 0.6rem; padding: 1rem 0; border-bottom: 1px solid var(--line); }}
.hyp .n {{ font-family: var(--serif); font-weight: 500; font-size: 1.7rem; line-height: 1; color: var(--brand); }}
.hyp .s {{ font-weight: 500; color: var(--ink); }}
.hyp .c {{ color: #3b3d42; font-size: 0.92rem; margin-top: 0.3rem; }}

/* footer */
.foot {{
  margin-top: 3.5rem; padding-top: 0.9rem; border-top: 1px solid var(--line);
  display: flex; justify-content: space-between; gap: 1rem; flex-wrap: wrap;
  font-size: 0.76rem; color: var(--muted);
}}

/* widgets */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: #75707a; opacity: 1; font-size: 0.84rem; }}
[data-testid="stExpander"] details {{ background: var(--card); border-color: var(--line); }}
[data-testid="stMultiSelectTagsContainer"] > span > span {{ background: #ede4eb !important; color: var(--brand) !important; }}
[data-testid="stMultiSelectTagsContainer"] > span > span * {{ color: var(--brand) !important; }}
[data-testid="stBaseButton-secondary"] {{ background: transparent; }}
[data-testid="stBaseButton-secondary"]:hover {{ border-color: var(--ink); color: var(--ink); }}
[data-testid="stDataFrame"] {{ border: 1px solid #e2dde3; border-radius: 6px; }}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] .filters-head) {{ background: var(--card); }}
.filters-head {{ font-family: var(--mono); font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase; color: var(--muted); }}
</style>
"""


# Added explanation: Render a prepared HTML fragment inside the Streamlit page.
def html(markup: str) -> None:
    """Render raw HTML; strips indentation so Markdown never turns it into a code block."""
    st.markdown(" ".join(line.strip() for line in markup.splitlines() if line.strip()), unsafe_allow_html=True)


# Added explanation: Apply the dashboard styling defined in the CSS string above.
def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# Added explanation: Set shared Plotly defaults so charts use the same fonts, colours and spacing.
def register_plot_theme() -> None:
    axis = dict(
        showgrid=False,
        zeroline=False,
        linecolor=LINE,
        ticks="",
        tickfont=dict(color=MUTED, size=11.5),
        title=dict(font=dict(color=MUTED, size=12), standoff=12),
        automargin=True,
    )
    template = go.layout.Template()
    template.layout = go.Layout(
        font=dict(family=FONT, size=12.5, color=INK),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=[BRAND, STEEL, MID, INK],
        xaxis=axis,
        yaxis={**axis, "showgrid": True, "gridcolor": GRID, "griddash": "dot", "linecolor": "rgba(0,0,0,0)"},
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=MUTED, size=12), title=None),
        hoverlabel=dict(bgcolor=INK, bordercolor=INK, font=dict(color="#fff", family=FONT)),
        margin=dict(l=8, r=8, t=28, b=8),
        bargap=0.42,
        barcornerradius=3,
    )
    pio.templates["study"] = template
    pio.templates.default = "study"


# Added explanation: Display a Plotly figure without the interactive toolbar.
def show_chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


# Added explanation: Show the small section label, main heading and optional introduction for a page.
def page_head(kicker: str, title: str, lede: str | None = None) -> None:
    html(
        f"""
        <div class="kicker">{kicker}</div>
        <div class="page-title">{title}</div>
        {f'<div class="lede">{lede}</div>' if lede else ''}
        """
    )


# Added explanation: Show a consistent subsection heading, with optional explanatory text and figure number.
def section(title: str, note: str | None = None, num: str | None = None) -> None:
    html(
        f"""
        <div class="section">
          <h3>{f'<span class="num">{num}</span>' if num else ''}{title}</h3>
          {f'<p>{note}</p>' if note else ''}
        </div>
        """
    )


# Added explanation: Render a row of summary cards for the key figures passed into this function.
def stat_strip(items: list[tuple], small: bool = False) -> None:
    cells = "".join(
        f'<div class="stat"><div class="label">{item[0]}</div><div class="value">{item[1]}</div>'
        + (f'<div class="note">{item[2]}</div>' if len(item) > 2 and item[2] else "")
        + "</div>"
        for item in items
    )
    html(f'<div class="stats{" small" if small else ""}">{cells}</div>')


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------


# Added explanation: Open the project database connection once and reuse it across Streamlit reruns.
@st.cache_resource
def get_conn():
    return connect(DB_PATH)


# Added explanation: Load the trained model artifact once and reuse it for profile scoring.
@st.cache_resource
def get_model():
    return joblib.load(MODEL_PATH)


# Added explanation: Format a decimal value as a percentage for display.
def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


# Added explanation: Format a number as New Taiwan Dollars for display.
def ntd(value: float) -> str:
    return f"NT${value:,.0f}"


# Added explanation: Convert a repayment-status code into its human-readable label.
def pay_caption(value: int) -> str:
    return PAY_LABELS.get(int(value), str(value))


# Added explanation: Check that the database and trained model exist, then load the study results.
def require_study():
    if not DB_PATH.exists() or not MODEL_PATH.exists():
        st.error(
            "The study files are not built yet. From the project folder run "
            "`python -m src.pipeline`, then start this app again."
        )
        st.stop()
    conn = get_conn()
    try:
        meta = meta_dict(conn)
        runs = read_sql(conn, "SELECT * FROM model_runs")
    except Exception:
        st.error("The database is missing study tables. Run `python -m src.pipeline` again.")
        st.stop()
    if not meta or runs.empty:
        st.error("The database is empty. Run `python -m src.pipeline`.")
        st.stop()
    return conn, meta, runs, get_model()


# Added explanation: Render the common dashboard header and its research-use warning.
def masthead() -> None:
    html(
        """
        <div class="mast">
          <span><b>Credit Default Study</b> &nbsp;·&nbsp; UCI file, Taiwan 2005</span>
          <span class="flag">Research prototype · not for credit decisions</span>
        </div>
        """
    )


# Added explanation: Show the deployed model, test AUC, threshold and dataset reference at the bottom.
def footer(meta) -> None:
    model = MODEL_LABELS.get(meta["selected_model"], meta["selected_model"])
    html(
        f"""
        <div class="foot">
          <span>Deployed model: {model} · Test AUC {float(meta['test_auc']):.3f} · Threshold {meta['threshold']}</span>
          <span>Yeh, I.-C. (2016). Default of credit card clients. UCI Machine Learning Repository.</span>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------


# Added explanation: Break a long chart label into shorter lines so it fits on the chart.
def _wrap(label: str, width: int = 12) -> str:
    lines, current = [], ""
    for word in str(label).split():
        if current and len(current) + 1 + len(word) > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    lines.append(current)
    return "<br>".join(lines)


# Added explanation: Build a bar chart of default rates for the supplied customer groups.
def _rate_bars(frame: pd.DataFrame, x_title: str, colour: str, floor: float) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=frame["bucket"].astype(str).map(_wrap),
            y=frame["default_rate"],
            marker_color=colour,
            text=frame["n"].map(lambda n: f"n = {n:,}"),
            textposition="outside",
            textfont=dict(size=11, color=MUTED),
            cliponaxis=False,
            hovertemplate="%{x}<br>Default rate %{y:.1%}<extra></extra>",
        )
    )
    fig.update_yaxes(tickformat=".0%", range=[0, max(floor, float(frame["default_rate"].max()) + 0.12)])
    fig.update_xaxes(title_text=x_title, tickangle=0)
    fig.update_layout(height=340, showlegend=False)
    return fig


# Added explanation: Calculate historical default rates for groups based on repayment delay.
def chart_delay(conn) -> go.Figure:
    frame = read_sql(
        conn,
        """
        SELECT
          CASE
            WHEN max_delay <= 0 THEN 'No delay'
            WHEN max_delay = 1 THEN '1 month late'
            WHEN max_delay = 2 THEN '2 months late'
            ELSE '3 or more months late'
          END AS bucket,
          AVG(default_next_month) AS default_rate,
          COUNT(*) AS n
        FROM customer_view
        WHERE source = 'uci'
        GROUP BY 1
        """,
    )
    order = ["No delay", "1 month late", "2 months late", "3 or more months late"]
    frame["bucket"] = pd.Categorical(frame["bucket"], order, ordered=True)
    frame = frame.sort_values("bucket")
    return _rate_bars(frame, "Worst repayment status in six months", BRAND, 0.75)


# Added explanation: Calculate historical default rates for groups based on credit utilisation.
def chart_util(conn) -> go.Figure:
    frame = read_sql(
        conn,
        """
        SELECT
          CASE
            WHEN util_recent_raw < 0 THEN 'Credit balance'
            WHEN util_recent_raw < 0.3 THEN 'Under 30%'
            WHEN util_recent_raw < 0.6 THEN '30% to 60%'
            WHEN util_recent_raw < 1 THEN '60% to 100%'
            ELSE 'Over the limit'
          END AS bucket,
          AVG(default_next_month) AS default_rate,
          COUNT(*) AS n
        FROM customer_view
        WHERE source = 'uci'
        GROUP BY 1
        """,
    )
    order = ["Credit balance", "Under 30%", "30% to 60%", "60% to 100%", "Over the limit"]
    frame["bucket"] = pd.Categorical(frame["bucket"], order, ordered=True)
    frame = frame.sort_values("bucket")
    return _rate_bars(frame, "Recent bill as a share of the credit limit", BRAND, 0.55)


# Added explanation: Build the overview page with dataset size, model performance and study workflow.
def page_overview(conn, meta, runs) -> None:
    selected = runs[runs["selected"] == 1].iloc[0]
    customers = int(meta["n_rows"])
    default_rate = float(meta["default_rate"])
    auc = float(selected["roc_auc"])
    recall = float(selected["recall_default"])
    precision = float(selected["precision_default"])
    threshold = float(selected["threshold"])
    model = MODEL_LABELS.get(selected["model_name"], selected["model_name"])

    page_head(
        "Overview",
        "Who misses next month’s payment?",
        f"A study of {customers:,} credit-card accounts from Taiwan, 2005, and a model that estimates "
        "the chance each one defaults in the following month.",
    )
    html(
        """
        <div class="notice"><span class="tag">Academic use</span>
        <span>Built on the public UCI Default of Credit Card Clients file. It is not a credit decision,
        and it must not be used to approve or refuse a real customer.</span></div>
        """
    )

    stat_strip(
        [
            ("Historical customers", f"{customers:,}"),
            ("Defaulted next month", pct(default_rate)),
            ("Held-out ROC-AUC", f"{auc:.3f}", "study target 0.75"),
            ("Held-out default recall", pct(recall), "study target 60%"),
        ]
    )
    html(
        f"""
        <div class="spec">
          <span>Deployed model <b>{model}</b></span>
          <span>Decision threshold <b>{threshold:.2f}</b></span>
          <span>Held-out precision <b>{pct(precision)}</b></span>
          <span>Test customers <b>{int(meta['n_test']):,}</b></span>
        </div>
        """
    )

    if auc < 0.75:
        st.warning("Held-out ROC-AUC is below the 0.75 study target.")
    if recall < 0.60:
        st.warning(
            "Held-out default recall is below 60%. The threshold was chosen on the "
            "validation split to aim for at least 60% recall there."
        )

    left, right = st.columns(2, gap="large")
    with left:
        section("Default rate by delay", num="FIG. 1")
        show_chart(chart_delay(conn))
        st.caption("Share of customers who defaulted the next month, by the worst status in the six-month history.")
    with right:
        section("Default rate by utilisation", num="FIG. 2")
        show_chart(chart_util(conn))
        st.caption("Recent bill divided by credit limit. Negative bills are credit balances.")

    section("How a score is produced")
    left, right = st.columns([1, 1.6], gap="large")
    with left:
        html(
            f"""
            <div class="split">
              <div style="flex:60;background:{BRAND}">60%</div>
              <div style="flex:20;background:{MID}">20%</div>
              <div style="flex:20;background:{STEEL}">20%</div>
            </div>
            <div class="split-legend">
              <div><i style="background:{BRAND}"></i><b>Fit</b> model fitting, five-fold CV</div>
              <div><i style="background:{MID}"></i><b>Validation</b> calibration and threshold</div>
              <div><i style="background:{STEEL}"></i><b>Test</b> every reported figure</div>
            </div>
            """
        )
    with right:
        st.markdown(
            f"""
The file is split **60% fit / 20% validation / 20% test**, stratified so each part
keeps the same default rate. Logistic regression, a decision tree, and a random
forest are compared with five-fold cross-validation on the fit set only.
**{MODEL_LABELS.get(meta['selected_model'], meta['selected_model'])}** had the
highest cross-validated ROC-AUC and is the deployed model.

Probabilities are adjusted with isotonic regression fit on the validation split.
The decision threshold is **{threshold:.2f}**. {meta['threshold_rule']}
A score at or above the threshold is a review flag, not a lending decision.
Sex, education, marital status, and age are not inputs to the score.
            """
        )
        with_protected = float(meta["test_auc_with_protected"])
        st.caption(
            f"A side run of the same algorithm that also received those four attributes "
            f"scored ROC-AUC {with_protected:.3f} on the test set, against {auc:.3f} without them."
        )


# ---------------------------------------------------------------------------
# Customers
# ---------------------------------------------------------------------------


# Added explanation: Add a parameterised SQL filter only when the user selected values for that field.
def _in_clause(column: str, values: list, clauses: list, params: list) -> None:
    if not values:
        return
    marks = ", ".join("?" for _ in values)
    clauses.append(f"{column} IN ({marks})")
    params.extend(values)


# Added explanation: Build the customer browser, apply filters and let the user open a customer record.
def page_customers(conn) -> None:
    page_head(
        "Customers",
        "Customer browser",
        "Filter the historical file and open any account. A score on a training or validation row "
        "is not an independent check; use held-out test rows for that.",
    )
    bounds = read_sql(
        conn,
        "SELECT MIN(age) AS min_age, MAX(age) AS max_age, MIN(limit_bal) AS min_limit, MAX(limit_bal) AS max_limit FROM customers WHERE source = 'uci'",
    ).iloc[0]
    filters, listing = st.columns([1, 2.4], gap="large")
    with filters:
        with st.container(border=True):
            html('<div class="filters-head">Filters</div>')
            sexes = st.multiselect("Sex", list(SEX_LABELS.values()), default=list(SEX_LABELS.values()))
            education = st.multiselect("Education", list(EDU_LABELS.values()), default=list(EDU_LABELS.values()))
            marriage = st.multiselect("Marital status", list(MAR_LABELS.values()), default=list(MAR_LABELS.values()))
            splits = st.multiselect(
                "Study split",
                list(SPLIT_LABELS.values()),
                default=list(SPLIT_LABELS.values()),
            )
            outcome = st.multiselect(
                "Observed outcome",
                ["Defaulted", "Paid", "No outcome (fictional)"],
                default=["Defaulted", "Paid", "No outcome (fictional)"],
            )
            tiers = st.multiselect("Risk tier", ["High", "Medium", "Low"], default=["High", "Medium", "Low"], help=TIER_NOTE)
            ages = st.slider("Age", int(bounds["min_age"]), int(bounds["max_age"]), (int(bounds["min_age"]), int(bounds["max_age"])))
            limits = st.slider(
                "Credit limit (NT$)",
                int(bounds["min_limit"]),
                int(bounds["max_limit"]),
                (int(bounds["min_limit"]), int(bounds["max_limit"])),
                step=10000,
            )

    sex_codes = [code for code, label in SEX_LABELS.items() if label in sexes]
    edu_codes = [code for code, label in EDU_LABELS.items() if label in education]
    mar_codes = [code for code, label in MAR_LABELS.items() if label in marriage]
    split_codes = [code for code, label in SPLIT_LABELS.items() if label in splits]
    clauses = ["age BETWEEN ? AND ?", "limit_bal BETWEEN ? AND ?"]
    params: list = [ages[0], ages[1], limits[0], limits[1]]
    _in_clause("sex", sex_codes, clauses, params)
    _in_clause("education", edu_codes, clauses, params)
    _in_clause("marriage", mar_codes, clauses, params)
    _in_clause("data_split", split_codes, clauses, params)
    _in_clause("risk_tier", tiers, clauses, params)
    outcome_sql = []
    if "Defaulted" in outcome:
        outcome_sql.append("default_next_month = 1")
    if "Paid" in outcome:
        outcome_sql.append("default_next_month = 0")
    if "No outcome (fictional)" in outcome:
        outcome_sql.append("default_next_month IS NULL")
    if outcome_sql:
        clauses.append("(" + " OR ".join(outcome_sql) + ")")
    else:
        clauses.append("0 = 1")

    where = " AND ".join(clauses)
    matched = read_sql(conn, f"SELECT COUNT(*) AS n FROM customer_view WHERE {where}", params).iloc[0]["n"]
    frame = read_sql(
        conn,
        f"""
        SELECT customer_id, limit_bal, age, sex, education, marriage, data_split,
               default_next_month, probability, risk_tier, late_count, util_recent_raw, source
        FROM customer_view
        WHERE {where}
        ORDER BY customer_id
        LIMIT 200
        """,
        params,
    )
    with listing:
        html(
            f"""
            <div class="spec" style="padding-top:0">
              <span><b>{int(matched):,}</b> customers match</span>
              <span>showing the first <b>{len(frame):,}</b></span>
            </div>
            """
        )
        if frame.empty:
            st.info("No customers match these filters.")
        else:
            display = pd.DataFrame(
                {
                    "Customer id": frame["customer_id"].astype(int),
                    "Credit limit": frame["limit_bal"].map(ntd),
                    "Age": frame["age"].astype(int),
                    "Sex": frame["sex"].map(SEX_LABELS),
                    "Education": frame["education"].map(EDU_LABELS),
                    "Split": frame["data_split"].map(SPLIT_LABELS),
                    "Observed default": frame["default_next_month"].map(
                        lambda v: "—" if pd.isna(v) else ("Yes" if int(v) == 1 else "No")
                    ),
                    "Score": frame["probability"].map(lambda v: "—" if pd.isna(v) else f"{100 * v:.1f}%"),
                    "Tier": frame["risk_tier"].fillna("—"),
                    "Late months": frame["late_count"].map(lambda v: f"{v:.0f}"),
                    "Utilisation": frame["util_recent_raw"].map(lambda v: pct(v) if pd.notna(v) else "—"),
                }
            )
            small = st.column_config.Column(width="small")
            st.dataframe(
                display,
                hide_index=True,
                width="stretch",
                height=520,
                column_config={"Customer id": small, "Age": small, "Sex": small, "Tier": small, "Late months": small},
            )
            export = read_sql(
                conn,
                f"""
                SELECT customer_id, limit_bal, age, sex, education, marriage, data_split,
                       default_next_month, probability, risk_tier, late_count, util_recent_raw
                FROM customer_view
                WHERE {where}
                ORDER BY customer_id
                """,
                params,
            )
            st.download_button(
                "Download matching rows (CSV)",
                export.to_csv(index=False).encode(),
                file_name="customers.csv",
                mime="text/csv",
            )

    section("Customer detail", "Open any customer by id, including fictional cases saved on the scoring page.")
    default_id = int(frame.iloc[0]["customer_id"]) if not frame.empty else 1
    st.session_state.setdefault("focus_id", default_id)
    id_col, _ = st.columns([1, 3])
    focus = id_col.number_input("Customer id", min_value=1, step=1, key="focus_id")
    row = read_sql(conn, "SELECT * FROM customer_view WHERE customer_id = ?", [int(focus)])
    if row.empty:
        st.error(f"No customer with id {int(focus)}.")
        return
    render_customer(row.iloc[0])


# Added explanation: Display one customer’s details, saved score and six-month payment history.
def render_customer(row: pd.Series) -> None:
    split = SPLIT_LABELS.get(row["data_split"], row["data_split"])
    observed = "No outcome" if pd.isna(row["default_next_month"]) else (
        "Defaulted" if int(row["default_next_month"]) == 1 else "Did not default"
    )
    stat_strip(
        [
            ("Credit limit", ntd(row["limit_bal"])),
            ("Age", int(row["age"])),
            ("Study role", split),
            ("Observed next month", observed),
        ],
        small=True,
    )
    st.caption(
        f"{SEX_LABELS.get(int(row['sex']), 'Unknown')} · "
        f"{EDU_LABELS.get(int(row['education']), 'Unknown')} · "
        f"{MAR_LABELS.get(int(row['marriage']), 'Unknown')} · "
        f"Source: {'public file' if row['source'] == 'uci' else 'fictional case entered in this app'}"
    )
    if row["source"] == "manual":
        labels = ["−5 mo", "−4 mo", "−3 mo", "−2 mo", "−1 mo", "Latest"]
    else:
        labels = [str(month).split()[0][:3] for month in HISTORY_MONTHS]
    history = pd.DataFrame(
        {
            "Month": labels,
            "Repayment status": [int(row[f"pay_{i}"]) for i in range(6, 0, -1)],
            "Bill": [float(row[f"bill_amt{i}"]) for i in range(6, 0, -1)],
            "Payment": [float(row[f"pay_amt{i}"]) for i in range(6, 0, -1)],
        }
    )

    score_col, status_col, money_col = st.columns([1.15, 1, 1.15], gap="large")
    with score_col:
        if pd.notna(row["probability"]):
            show_score_card(
                float(row["probability"]),
                float(row["score_threshold"]),
                str(row["risk_tier"]),
                MODEL_LABELS.get(row["model_name"], str(row["model_name"])),
            )
            if row["data_split"] == "train_fit":
                st.caption("This row was used while fitting, so the score is not an independent test.")
            elif row["data_split"] == "validation":
                st.caption("This row was part of the validation split used to calibrate probabilities and choose the threshold.")
            elif row["data_split"] == "test":
                st.caption("Held-out score. This customer was not used to fit the model or choose the threshold.")
        else:
            st.info("No score stored for this customer.")
    with status_col:
        colours = [HIGH if v >= 1 else (LOW if v <= -1 else STEEL) for v in history["Repayment status"]]
        fig = go.Figure(
            go.Bar(
                x=history["Month"],
                y=history["Repayment status"],
                marker_color=colours,
                hovertemplate="%{x}<br>Status %{y}<extra></extra>",
            )
        )
        fig.update_layout(height=300, title=dict(text="Repayment status", font=dict(size=13, color=INK), x=0, y=0.98))
        fig.update_yaxes(zeroline=True, zerolinecolor=LINE, dtick=1)
        fig.update_xaxes(tickangle=0)
        show_chart(fig)
        st.caption("−2 no consumption, −1 paid in full, 0 revolving, 1+ months late.")
    with money_col:
        fig = go.Figure()
        fig.add_bar(name="Bill", x=history["Month"], y=history["Bill"], marker_color=STEEL)
        fig.add_bar(name="Payment", x=history["Month"], y=history["Payment"], marker_color=BRAND)
        fig.update_layout(barmode="group", bargap=0.3, height=300, legend=dict(x=1, xanchor="right"),
                          title=dict(text="Bill and payment (NT$)", font=dict(size=13, color=INK), x=0, y=0.98))
        fig.update_yaxes(tickformat="~s")
        fig.update_xaxes(tickangle=0)
        show_chart(fig)


# Added explanation: Display the predicted default probability, risk tier and decision threshold.
def show_score_card(probability: float, threshold: float, tier: str, model_name: str) -> None:
    style = TIER_STYLE.get(tier, {"fg": INK, "soft": "#ebe6ea"})
    flagged = probability >= threshold
    fill = min(max(probability, 0.0), 1.0) * 100
    thr = min(max(threshold, 0.0), 1.0) * 100
    html(
        f"""
        <div class="score">
          <div class="top">
            <span>Estimated probability of default next month</span>
            <span class="pill" style="background:{style['soft']};color:{style['fg']}">{tier} tier</span>
          </div>
          <div class="big">{100 * probability:.1f}<span>%</span></div>
          <div class="track">
            <div class="fill" style="width:{fill:.1f}%;background:{style['fg']}"></div>
            <div class="thr" style="left:{thr:.1f}%"><span>threshold {threshold:.2f}</span></div>
          </div>
          <div class="axis"><span>0%</span><span>50%</span><span>100%</span></div>
          <p>From {model_name}. {"At or above" if flagged else "Below"} the study threshold,
          so the case is <b>{"flagged for review" if flagged else "not flagged"}</b>.</p>
        </div>
        """
    )
    st.caption(TIER_NOTE)


# ---------------------------------------------------------------------------
# Score a profile
# ---------------------------------------------------------------------------


# Added explanation: Convert the scoring form values into the raw customer record expected by the project.
def _record_from_state() -> dict:
    def month(index: int, field: str, recent_key: str):
        if st.session_state.get("earlier_same", True) and index > 1:
            return st.session_state[recent_key]
        return st.session_state[f"{field}{index}"]

    sex = {label: code for code, label in SEX_LABELS.items()}[st.session_state["sex_label"]]
    education = {label: code for code, label in EDU_LABELS.items()}[st.session_state["edu_label"]]
    marriage = {label: code for code, label in MAR_LABELS.items()}[st.session_state["mar_label"]]
    row = {
        "customer_id": 0,
        "limit_bal": float(st.session_state["limit_bal"]),
        "sex": sex,
        "education": education,
        "marriage": marriage,
        "age": int(st.session_state["age"]),
        "default_next_month": None,
        "source": "manual",
        "data_split": "manual",
    }
    for index in range(1, 7):
        row[f"pay_{index}"] = int(month(index, "pay_", "pay_1"))
        row[f"bill_amt{index}"] = float(month(index, "bill_amt", "bill_amt1"))
        row[f"pay_amt{index}"] = float(month(index, "pay_amt", "pay_amt1"))
    return row


# Added explanation: Set initial values for the scoring form when it is first opened.
def _ensure_score_state() -> None:
    base = dict(PRESETS["Keeps up"])
    for key, value in base.items():
        st.session_state.setdefault(key, value)
    for index in range(2, 7):
        st.session_state.setdefault(f"pay_{index}", base["pay_1"])
        st.session_state.setdefault(f"bill_amt{index}", base["bill_amt1"])
        st.session_state.setdefault(f"pay_amt{index}", base["pay_amt1"])


# Added explanation: Fill the scoring form with one of the example fictional customer profiles.
def _apply_preset(name: str) -> None:
    for key, value in PRESETS[name].items():
        st.session_state[key] = value
    recent_pay = st.session_state["pay_1"]
    recent_bill = st.session_state["bill_amt1"]
    recent_paid = st.session_state["pay_amt1"]
    for index in range(2, 7):
        st.session_state.setdefault(f"pay_{index}", recent_pay)
        st.session_state.setdefault(f"bill_amt{index}", recent_bill)
        st.session_state.setdefault(f"pay_amt{index}", recent_paid)
        if name != "Falling behind":
            st.session_state[f"pay_{index}"] = recent_pay
            st.session_state[f"bill_amt{index}"] = recent_bill
            st.session_state[f"pay_amt{index}"] = recent_paid
    st.rerun()


# Added explanation: Build the fictional-profile scoring page and optionally save the scored case.
def page_score(conn, artifact) -> None:
    page_head(
        "Scoring",
        "Score a fictional profile",
        "Adjust the six-month history and watch the estimate move. Do not enter a real person’s "
        "information. Saved cases are marked fictional and have no observed default.",
    )
    _ensure_score_state()
    st.caption("Start from a preset")
    p1, p2, p3, _ = st.columns([1, 1, 1, 1.4])
    if p1.button("Keeps up", width="stretch"):
        _apply_preset("Keeps up")
    if p2.button("Falling behind", width="stretch"):
        _apply_preset("Falling behind")
    if p3.button("Paid in full", width="stretch"):
        _apply_preset("Paid in full")

    form, result = st.columns([1.1, 1], gap="large")
    with form:
        section("Most recent month")
        st.number_input("Credit limit (NT$)", min_value=10000, max_value=1000000, step=10000, key="limit_bal")
        st.selectbox("Repayment status", list(PAY_LABELS), format_func=lambda v: PAY_LABELS[v], key="pay_1")
        b, p = st.columns(2)
        b.number_input("Bill (NT$)", min_value=-200000, max_value=1000000, step=1000, key="bill_amt1")
        p.number_input("Payment (NT$)", min_value=0, max_value=1000000, step=1000, key="pay_amt1")
        st.toggle("Earlier five months match the most recent month", key="earlier_same")
        if not st.session_state["earlier_same"]:
            section("Earlier months")
            widths = [0.75, 1.45, 1.15, 1.15]
            head = st.columns(widths, vertical_alignment="bottom")
            for col, text in zip(head, ["Month", "Status", "Bill (NT$)", "Payment (NT$)"]):
                col.caption(text)
            for index, label in enumerate(
                ["1 month earlier", "2 months earlier", "3 months earlier", "4 months earlier", "5 months earlier"],
                start=2,
            ):
                c0, c1, c2, c3 = st.columns(widths, vertical_alignment="center")
                c0.markdown(f"<span class='month-label'>−{index - 1} mo.</span>", unsafe_allow_html=True)
                c1.selectbox(
                    f"Status, {label}",
                    list(PAY_LABELS),
                    format_func=lambda v: PAY_LABELS[v],
                    key=f"pay_{index}",
                    label_visibility="collapsed",
                )
                c2.number_input(f"Bill, {label}", min_value=-200000, max_value=1000000, step=1000,
                                key=f"bill_amt{index}", label_visibility="collapsed")
                c3.number_input(f"Payment, {label}", min_value=0, max_value=1000000, step=1000,
                                key=f"pay_amt{index}", label_visibility="collapsed")
        st.write("")
        with st.expander("Portfolio attributes, stored but not used in the score"):
            st.selectbox("Sex", list(SEX_LABELS.values()), key="sex_label")
            st.selectbox("Education", list(EDU_LABELS.values()), key="edu_label")
            st.selectbox("Marital status", list(MAR_LABELS.values()), key="mar_label")
            st.number_input("Age", min_value=18, max_value=100, step=1, key="age")

    raw = _record_from_state()
    features = add_features(pd.DataFrame([raw]))
    probability = float(score_features(features, artifact)[0])
    threshold = float(artifact["threshold"])
    tier = risk_tier(probability, threshold)
    with result:
        section("Estimate")
        show_score_card(
            probability,
            threshold,
            tier,
            MODEL_LABELS.get(artifact["model_name"], artifact["model_name"]),
        )
        reference = read_sql(conn, "SELECT * FROM driver_reference")
        ref = {row["feature"]: row for _, row in reference.iterrows()}
        drivers = pd.DataFrame(
            [
                {"Driver": "Late months in six", "This profile": f"{features.iloc[0]['late_count']:.0f}", "Historical median": f"{ref['late_count']['median']:.0f}"},
                {"Driver": "Worst repayment status", "This profile": pay_caption(features.iloc[0]["max_delay"]), "Historical median": pay_caption(ref["max_delay"]["median"])},
                {"Driver": "Recent bill / limit", "This profile": pct(features.iloc[0]["util_recent_raw"]), "Historical median": pct(ref["util_recent_raw"]["median"])},
                {"Driver": "Payment / same-month statement", "This profile": f"{features.iloc[0]['pay_ratio_recent_raw']:.2f}", "Historical median": f"{ref['pay_ratio_recent_raw']['median']:.2f}"},
                {"Driver": "Credit limit", "This profile": ntd(raw["limit_bal"]), "Historical median": ntd(ref["limit_bal"]["median"])},
            ]
        )
        section("Against the historical file")
        rows = "".join(
            f"<tr><td>{r['Driver']}</td><td>{r['This profile']}</td><td>{r['Historical median']}</td></tr>"
            for _, r in drivers.iterrows()
        )
        html(
            f'<table class="cmp"><thead><tr><th>Driver</th><th>This profile</th>'
            f"<th>Historical median</th></tr></thead><tbody>{rows}</tbody></table>"
        )
        st.caption(
            "Late months and high utilisation are the patterns most often tied to default in this file. "
            "The payment figure is the recorded payment relative to the same-month statement amount. "
            "When that statement amount is zero or negative, the ratio is set to 1. "
            "That assignment is a calculation convention. It does not show that a particular bill was paid in full. "
            "These are associations, not causes."
        )
        if st.button("Save fictional case", type="primary"):
            customer_id = insert_manual(
                conn,
                raw,
                features.iloc[0].to_dict(),
                probability,
                threshold,
                artifact["model_name"],
            )
            st.success(f"Saved as customer {customer_id} at {now_uk()}. Rebuilding the study deletes fictional cases.")

    saved = read_sql(
        conn,
        """
        SELECT customer_id, probability, risk_tier, created_at
        FROM customer_view
        WHERE source = 'manual'
        ORDER BY customer_id DESC
        LIMIT 8
        """,
    )
    section("Saved fictional cases", "Each saved case appears in the customer browser and can be opened by id.")
    if saved.empty:
        st.info("None yet.")
    else:
        saved = saved.rename(
            columns={
                "customer_id": "Customer id",
                "probability": "Score",
                "risk_tier": "Tier",
                "created_at": "Saved",
            }
        )
        saved["Score"] = saved["Score"].map(lambda v: pct(v))
        st.dataframe(saved, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


# Added explanation: Compare model results and display the selected model’s evaluation charts.
def page_models(conn, meta, runs) -> None:
    page_head(
        "Models",
        "Model comparison",
        "Test-set figures. Each model’s threshold was chosen on validation only. The deployed model "
        "is the one with the highest fit-set cross-validated ROC-AUC.",
    )
    order = ["baseline", "logistic_regression", "decision_tree", "random_forest"]
    view = runs.copy()
    view["model_name"] = pd.Categorical(view["model_name"], order, ordered=True)
    view = view.sort_values("model_name")
    display = pd.DataFrame(
        {
            "Model": view["model_name"].map(lambda name: MODEL_LABELS.get(name, name)),
            "Deployed": view["selected"].map(lambda v: "Yes" if int(v) == 1 else ""),
            "CV AUC": view["cv_auc_mean"].map(lambda v: f"{v:.3f}"),
            "Test AUC": view["roc_auc"].map(lambda v: f"{v:.3f}"),
            "Average precision": view["pr_auc"].map(lambda v: f"{v:.3f}"),
            "Brier": view["brier"].map(lambda v: f"{v:.3f}"),
            "Precision": view["precision_default"].map(pct),
            "Recall": view["recall_default"].map(pct),
            "F1": view["f1_default"].map(lambda v: f"{v:.3f}"),
            "Threshold": view["threshold"].map(lambda v: f"{v:.2f}"),
            "Missed defaults": view["fn"].astype(int),
            "False alarms": view["fp"].astype(int),
        }
    )
    st.dataframe(display, hide_index=True, width="stretch")
    st.download_button(
        "Download model table (CSV)",
        display.to_csv(index=False).encode(),
        file_name="model_comparison.csv",
        mime="text/csv",
    )

    selected = runs[runs["selected"] == 1].iloc[0]
    left, right = st.columns(2, gap="large")
    with left:
        section("Test ROC-AUC by model", num="FIG. 3")
        colours = [BRAND if int(v) == 1 else "#d8ced6" for v in view["selected"]]
        fig = go.Figure(
            go.Bar(
                x=display["Model"].map(_wrap),
                y=view["roc_auc"],
                marker_color=colours,
                text=view["roc_auc"].map(lambda v: f"{v:.3f}"),
                textposition="outside",
                textfont=dict(size=11, color=MUTED),
                cliponaxis=False,
                hovertemplate="%{x}<br>ROC-AUC %{y:.3f}<extra></extra>",
            )
        )
        fig.update_yaxes(range=[0.4, 0.9], title_text="Test ROC-AUC")
        fig.update_xaxes(tickangle=0)
        fig.add_hline(y=0.75, line_dash="dot", line_color=INK, line_width=1.2,
                      annotation_text="0.75 target", annotation_font=dict(color=INK, size=11),
                      annotation_position="top left")
        fig.update_layout(height=340, showlegend=False)
        show_chart(fig)
        st.caption("Deployed model in plum.")
    with right:
        section("Deployed model, confusion matrix", num="FIG. 4")
        matrix = pd.DataFrame(
            [[int(selected["tn"]), int(selected["fp"])], [int(selected["fn"]), int(selected["tp"])]],
            index=["Paid", "Defaulted"],
            columns=["Not flagged", "Flagged"],
        )
        fig = px.imshow(
            matrix,
            text_auto=",",
            color_continuous_scale=["#f1ecf0", BRAND],
            labels=dict(x="Model", y="Observed", color="Customers"),
            aspect="auto",
        )
        fig.update_traces(textfont=dict(size=16, family=SERIF))
        fig.update_layout(height=340, coloraxis_showscale=False)
        fig.update_xaxes(side="top", showline=False)
        fig.update_yaxes(showgrid=False)
        show_chart(fig)
        recall = float(selected["recall_default"])
        precision = float(selected["precision_default"])
        st.caption(
            f"Of customers who defaulted, the model flagged {pct(recall)}. "
            f"Of the flags, {pct(precision)} were actual defaults. "
            f"Missed defaults: {int(selected['fn']):,}. False alarms: {int(selected['fp']):,}."
        )

    section("Calibration on the test set", num="FIG. 5")
    bins = read_sql(conn, "SELECT * FROM calibration_bins ORDER BY bin_id")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
                   line=dict(color="#a89ea7", dash="dot", width=1.2), hoverinfo="skip")
    )
    fig.add_trace(
        go.Scatter(
            x=bins["mean_predicted"],
            y=bins["fraction_positive"],
            mode="lines+markers",
            name="Model",
            line=dict(color=BRAND, width=2.2),
            marker=dict(size=7, color=BRAND, line=dict(color=PAPER, width=1.5)),
        )
    )
    fig.update_layout(
        xaxis_title="Mean predicted probability",
        yaxis_title="Observed default rate",
        height=360,
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, griddash="dot", tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    show_chart(fig)
    st.caption(
        f"Brier score on the test set is {float(selected['brier']):.3f} (lower is better). "
        "Points near the diagonal mean the probability matches the observed frequency."
    )

    section("Cost ratios on the validation split")
    costs = read_sql(conn, "SELECT * FROM cost_thresholds")
    costs_view = pd.DataFrame(
        {
            "Missed-default cost : false-alarm cost": costs["cost_ratio"],
            "Threshold": costs["threshold"].map(lambda v: f"{v:.2f}"),
            "Validation precision": costs["precision_default"].map(pct),
            "Validation recall": costs["recall_default"].map(pct),
            "False alarms": costs["fp"].astype(int),
            "Missed defaults": costs["fn"].astype(int),
            "Expected cost": costs["expected_cost"].map(lambda v: f"{v:,.0f}"),
        }
    )
    st.dataframe(costs_view, hide_index=True, width="stretch")
    st.caption(
        "Expected cost counts each missed default at the stated multiple of a false alarm. "
        "The deployed threshold is the 5:1 row, provided validation recall stays at or above 60%. "
        "These counts are validation counts, not the test-set counts in the table above. "
        "The file has no loss or recovery amounts, so this is not a money saving."
    )
    with st.expander("Model notes"):
        for _, row in view.iterrows():
            st.markdown(f"**{MODEL_LABELS.get(row['model_name'], row['model_name'])}.** {row['notes']}")


# ---------------------------------------------------------------------------
# Fairness
# ---------------------------------------------------------------------------


# Added explanation: Compare model outcomes across groups and display feature and error summaries.
def page_fairness(conn, runs) -> None:
    page_head(
        "Fairness",
        "Fairness and drivers",
        "The deployed score does not use sex, education, marital status, or age. Gaps can still appear, "
        "because repayment behaviour is not evenly spread across groups.",
    )
    st.markdown(
        "The figures below are the held-out test set. A higher flag rate in a group that also "
        "defaults more often is not, by itself, evidence of a broken model. A gap in default "
        "recall means missed defaults are uneven."
    )
    fairness = read_sql(conn, "SELECT * FROM fairness ORDER BY attribute, group_name")
    options = fairness["attribute"].unique().tolist()
    attribute = st.segmented_control("Group by", options, default=options[0]) or options[0]
    part = fairness[fairness["attribute"] == attribute].copy()
    show = pd.DataFrame(
        {
            "Group": part["group_name"],
            "Customers": part["n"].astype(int),
            "Defaults": part["defaults"].astype(int),
            "Default rate": part["default_rate"].map(pct),
            "Average score": part["avg_score"].map(pct),
            "Flag rate": part["flag_rate"].map(pct),
            "Default recall": part["default_recall"].map(lambda v: "—" if pd.isna(v) else pct(v)),
            "False alarm rate": part["false_positive_rate"].map(lambda v: "—" if pd.isna(v) else pct(v)),
        }
    )
    recalls = part["default_recall"].dropna()
    if len(recalls) >= 2 and float(recalls.max() - recalls.min()) >= 0.10:
        st.warning(
            f"Default recall differs by {100 * float(recalls.max() - recalls.min()):.0f} percentage points "
            f"across {attribute.lower()} groups on the test set. Treat that as a disparity to report, "
            "not as a lending rule."
        )
    fig = go.Figure()
    fig.add_bar(name="Default rate", x=part["group_name"], y=part["default_rate"], marker_color=STEEL)
    fig.add_bar(name="Flag rate", x=part["group_name"], y=part["flag_rate"], marker_color=BRAND)
    fig.update_layout(barmode="group", bargap=0.35, yaxis_tickformat=".0%", height=340)
    fig.update_xaxes(tickangle=0)
    show_chart(fig)
    st.dataframe(show, hide_index=True, width="stretch")

    section("What the models use")
    selected_name = runs[runs["selected"] == 1].iloc[0]["model_name"]
    tabs = st.tabs(["Deployed model", "Logistic regression coefficients"])
    with tabs[0]:
        _importance_chart(conn, selected_name, absolute=True)
    with tabs[1]:
        st.caption("Signed coefficients on standardised inputs. A positive value raises the log-odds of default. This model may not be the one deployed.")
        _importance_chart(conn, "logistic_regression", absolute=False)

    section(
        "Errors on the test set",
        "Missed defaults and false alarms are described here so the two error types can be compared. "
        "Means are not explanations of individual cases.",
    )
    profiles = read_sql(conn, "SELECT * FROM error_profiles")
    profile_view = pd.DataFrame(
        {
            "Outcome": profiles["outcome"],
            "Customers": profiles["n"].astype(int),
            "Mean limit": profiles["mean_limit"].map(lambda v: "—" if pd.isna(v) else ntd(v)),
            "Mean late months": profiles["mean_late_count"].map(lambda v: "—" if pd.isna(v) else f"{v:.2f}"),
            "Mean utilisation": profiles["mean_util"].map(lambda v: "—" if pd.isna(v) else pct(v)),
            "Mean age": profiles["mean_age"].map(lambda v: "—" if pd.isna(v) else f"{v:.1f}"),
            "Share female": profiles["share_female"].map(lambda v: "—" if pd.isna(v) else pct(v)),
        }
    )
    st.dataframe(profile_view, hide_index=True, width="stretch")


# Added explanation: Plot feature importance or signed logistic-regression coefficients for a model.
def _importance_chart(conn, model_name: str, absolute: bool) -> None:
    frame = read_sql(conn, "SELECT * FROM feature_importance WHERE model_name = ?", [model_name])
    if frame.empty:
        st.info("No importance rows for this model.")
        return
    frame["label"] = frame["feature"].map(lambda name: FEATURE_TITLES.get(name, name))
    if absolute or frame["signed"].isna().all():
        frame = frame.sort_values("importance", ascending=True)
        fig = go.Figure(go.Bar(x=frame["importance"], y=frame["label"], orientation="h", marker_color=BRAND,
                               hovertemplate="%{y}<br>%{x:.3f}<extra></extra>"))
        fig.update_layout(xaxis_title=frame["kind"].iloc[0], yaxis_title="", height=480, bargap=0.3)
    else:
        frame = frame.sort_values("signed")
        colours = [HIGH if v > 0 else LOW for v in frame["signed"]]
        fig = go.Figure(go.Bar(x=frame["signed"], y=frame["label"], orientation="h", marker_color=colours,
                               hovertemplate="%{y}<br>%{x:.3f}<extra></extra>"))
        fig.update_layout(
            xaxis_title="Standardised coefficient (positive means higher default log-odds)",
            yaxis_title="",
            height=480,
            bargap=0.3,
        )
        fig.update_xaxes(zeroline=True, zerolinecolor=MUTED, zerolinewidth=1)
    fig.update_xaxes(showgrid=True, gridcolor=GRID, griddash="dot")
    fig.update_yaxes(showgrid=False)
    show_chart(fig)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


# Added explanation: Display data-quality checks, hypothesis-test results and the field dictionary.
def page_data(conn, meta) -> None:
    page_head(
        "Data",
        "Data and checks",
        "Quality checks run on every build, five plain-language tests of the historical file, "
        "and a dictionary of every field.",
    )
    checks = read_sql(conn, "SELECT status, check_name, detail FROM quality_checks")
    counts = checks["status"].value_counts()
    stat_strip(
        [
            ("Checks run", f"{len(checks):,}"),
            ("Passed", f"{int(counts.get('pass', 0)):,}"),
            ("Warnings", f"{int(counts.get('warn', 0)):,}"),
            ("Failed", f"{int(counts.get('fail', 0)):,}"),
        ],
        small=True,
    )
    st.write("")
    st.dataframe(
        checks.rename(columns={"status": "Status", "check_name": "Check", "detail": "Detail"}),
        hide_index=True,
        width="stretch",
    )
    failed = checks[checks["status"] == "fail"]
    if failed.empty:
        st.caption("No failed checks. Warnings, if any, are informational and the rows were handled by the rule in the detail.")
    else:
        st.error("At least one check failed. Read the detail column before trusting the scores.")

    section(
        "Five statements about the historical file",
        "These tests describe the 2005 portfolio. They are not the model, and a small p-value on "
        "30,000 rows can sit next to a modest gap.",
    )
    hypotheses = read_sql(conn, "SELECT * FROM hypotheses ORDER BY hypothesis_id")
    items = "".join(
        f'<div class="hyp"><div class="n">{int(row["hypothesis_id"])}</div>'
        f'<div><div class="s">{row["statement"]}</div><div class="c">{row["conclusion"]}</div></div></div>'
        for _, row in hypotheses.iterrows()
    )
    html(items)

    section("Field dictionary")
    dictionary = read_sql(conn, "SELECT column_name, description, value_notes FROM data_dictionary")
    st.dataframe(
        dictionary.rename(columns={"column_name": "Field", "description": "Description", "value_notes": "Values"}),
        hide_index=True,
        width="stretch",
    )

    section("What this build leaves out")
    st.markdown(
        f"""
The study target was ROC-AUC of at least 0.75 and default recall of at least 60%
at a cost-based threshold. Deployed test AUC is **{float(meta['test_auc']):.3f}**
({'meets' if meta['meets_auc_target'] == 'yes' else 'does not meet'} the AUC target).
Seed {meta['seed']}. scikit-learn {meta['sklearn_version']}.

Kept simple on purpose: one stratified split, five-fold cross-validation rather than
repeated cross-validation, class weights rather than SMOTE, no gradient boosting,
and no SHAP. Rebuilding the database with `python -m src.pipeline` replaces scores
and deletes fictional cases.
        """
    )


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


# Added explanation: Configure the Streamlit app, load the study and connect the dashboard pages.
def main() -> None:
    st.set_page_config(page_title="Credit default study", layout="wide")
    inject_css()
    register_plot_theme()
    conn, meta, runs, artifact = require_study()

    pages = [
        st.Page(lambda: page_overview(conn, meta, runs), title="Overview", url_path="overview", default=True),
        st.Page(lambda: page_customers(conn), title="Customers", url_path="customers"),
        st.Page(lambda: page_score(conn, artifact), title="Score a profile", url_path="score"),
        st.Page(lambda: page_models(conn, meta, runs), title="Models", url_path="models"),
        st.Page(lambda: page_fairness(conn, runs), title="Fairness", url_path="fairness"),
        st.Page(lambda: page_data(conn, meta), title="Data and checks", url_path="data"),
    ]
    page = st.navigation(pages, position="top")
    masthead()
    page.run()
    footer(meta)


if __name__ == "__main__":
    main()
