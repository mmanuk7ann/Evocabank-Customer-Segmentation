import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# PAGE CONFIG
st.set_page_config(
    page_title="Evocabank | Customer Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# SEGMENT METADATA
SEGMENT_NAMES = {
    0: "Active Daily Borrowers",
    1: "Dormant Debt Servicers",
    2: "Conservative High-Value Savers",
    3: "High-Net-Worth Holistic VIPs",
}
SEGMENT_COLORS = {
    0: "#2E86AB",
    1: "#E84855",
    2: "#3BB273",
    3: "#F4845F",
}
SEGMENT_ICONS = {0: "💳", 1: "💤", 2: "🏦", 3: "👑"}
SEGMENT_DESC = {
    0: "Credit-reliant digital users with high app engagement but no savings products.",
    1: "Nearly inactive clients servicing existing loans — high churn risk post-repayment.",
    2: "Loan-free, high-balance savers who make large, infrequent transactions.",
    3: "Fully integrated power users — the primary drivers of bank profitability.",
}
SEGMENT_STRATEGY = {
    0: "Prioritize deposit conversion. Implement Cashback-to-Savings or Round-up Deposit features to build savings balances without changing daily spending habits.",
    1: "Aggressive re-engagement required. Offer app-exclusive incentives (e.g. discounted interest on next loan) tied to card activity before the current loan closes.",
    2: "Target with wealth management products — tiered Term Deposits, investment funds, or insurance — to maximize wallet share of idle cash.",
    3: "Protect at all costs. White-glove service, exclusive digital perks, and referral programs. This segment drives profitability and attracts new high-value clients.",
}

# UTILITY
def fmt_amd(val):
    """Format a numeric AMD value into a clean readable string."""
    try:
        val = float(val)
    except (TypeError, ValueError):
        return "N/A"
    if val >= 1e9:  return f"{val / 1e9:.2f}B AMD"
    if val >= 1e6:  return f"{val / 1e6:.2f}M AMD"
    if val >= 1e3:  return f"{val / 1e3:.0f}K AMD"
    return f"{val:,.0f} AMD"


# GLOBAL STYLES
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

/* Sidebar */
[data-testid="stSidebar"] { border-right: 1px solid #1e2a3a; }
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stRadio label p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #e2e8f0 !important;
}
section[data-testid="stSidebar"] > div { background: #0a0f1e !important; }

/* Main */
.stApp { background: #f0f4f8 !important; }
.main .block-container { padding-top: 2rem; }

/* KPI cards */
.kpi-card {
    background: white;
    border-radius: 12px;
    padding: 24px 20px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.08), 0 4px 16px rgba(0,0,0,0.04);
    border-left: 4px solid #2E86AB;
    height: 100%;
}
.kpi-label {
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em;
    text-transform: uppercase; color: #64748b; margin-bottom: 8px;
}
.kpi-value {
    font-size: 1.7rem; font-weight: 700; color: #0f172a;
    font-family: 'DM Mono', monospace; line-height: 1.2;
}
.kpi-sub { font-size: 0.75rem; color: #94a3b8; margin-top: 4px; }

/* Segment cards */
.seg-card {
    background: white;
    border-radius: 12px;
    padding: 20px 22px;
    margin-bottom: 14px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    border-left: 5px solid;
}
.seg-name  { font-size: 1rem; font-weight: 700; color: #0f172a; margin-bottom: 4px; }
.seg-desc  { font-size: 0.82rem; color: #475569; line-height: 1.55; margin-bottom: 8px; }
.seg-strat { font-size: 0.78rem; color: #64748b; line-height: 1.55;
             border-top: 1px solid #f1f5f9; padding-top: 8px; margin-top: 4px; }
.seg-badge {
    display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: 0.70rem; font-weight: 600; letter-spacing: 0.04em;
    color: white; margin-bottom: 10px;
}

/* Profile header (Client Lookup) */
.profile-header {
    background: linear-gradient(135deg, #0a0f1e 0%, #1a2744 100%);
    border-radius: 16px; padding: 32px; color: white; margin-bottom: 24px;
}
.profile-id {
    font-family: 'DM Mono', monospace; font-size: 0.82rem;
    color: #94a3b8; letter-spacing: 0.1em; margin-bottom: 6px;
}
.profile-name { font-size: 1.6rem; font-weight: 700; margin-bottom: 8px; }

/* Metric tiles */
.metric-tile {
    background: white; border-radius: 10px; padding: 18px;
    text-align: center; box-shadow: 0 1px 3px rgba(0,0,0,0.07);
}
.metric-tile-label {
    font-size: 0.70rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.07em; color: #94a3b8; margin-bottom: 6px;
}
.metric-tile-val {
    font-size: 1.3rem; font-weight: 700; color: #0f172a;
    font-family: 'DM Mono', monospace;
}

/* Behavioral row */
.behav-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 9px 0; border-bottom: 1px solid #f1f5f9;
}
.behav-label { font-size: 0.82rem; color: #64748b; }
.behav-val   { font-size: 0.88rem; font-weight: 600; color: #0f172a;
               font-family: 'DM Mono', monospace; }

/* Section titles */
.section-title {
    font-size: 1.05rem; font-weight: 700; color: #0f172a;
    letter-spacing: -0.01em; margin: 28px 0 16px 0;
    padding-bottom: 8px; border-bottom: 2px solid #e2e8f0;
}

/* Page header */
.page-title { font-size: 1.7rem; font-weight: 700; color: #0f172a; letter-spacing: -0.02em; }
.page-sub   { font-size: 0.88rem; color: #64748b; margin-top: 4px; margin-bottom: 4px; }
</style>
""", unsafe_allow_html=True)


# DATA LOADING
@st.cache_data
def load_data():
    file_path = BASE_DIR / "outputs" / "final_customer_segments.csv"
    df = pd.read_csv(file_path)
    df['client_id']     = df['client_id'].astype(str)
    df['segment_name']  = df['cluster'].map(SEGMENT_NAMES)
    df['segment_color'] = df['cluster'].map(SEGMENT_COLORS)
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error("⚠️  `final_customer_segments.csv` not found in the `outputs/` folder. "
             "Run `analysis.ipynb` first to generate it.")
    st.stop()


# SIDEBAR
with st.sidebar:
    st.markdown("""
    <div style='padding:20px 0 28px 0;'>
        <div style='font-size:1.35rem; font-weight:700; color:white; letter-spacing:-0.01em;'>
            🏦 Evocabank
        </div>
        <div style='font-size:0.72rem; color:#64748b; margin-top:4px;
                    letter-spacing:0.06em; text-transform:uppercase;'>
            Customer Intelligence
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["📊  Executive Summary", "🔍  Client Lookup", "📈  Segment Migration"],
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border-color:#1e2a3a; margin:24px 0;'>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style='font-size:0.72rem; color:#475569; line-height:2;'>
        <div style='color:#94a3b8; font-weight:600; letter-spacing:0.06em;
                    text-transform:uppercase; margin-bottom:6px;'>Dataset Info</div>
        <div>Clients&nbsp;&nbsp;&nbsp;
            <span style='color:#e2e8f0; font-family:monospace;'>{len(df):,}</span></div>
        <div>Segments&nbsp;
            <span style='color:#e2e8f0; font-family:monospace;'>4</span></div>
        <div>Algorithm
            <span style='color:#e2e8f0; font-family:monospace;'>&nbsp;K-Means</span></div>
        <div>Scaler&nbsp;&nbsp;&nbsp;&nbsp;
            <span style='color:#e2e8f0; font-family:monospace;'>RobustScaler</span></div>
    </div>
    """, unsafe_allow_html=True)


# PAGE 1 EXECUTIVE SUMMARY
if "Executive Summary" in page:

    st.markdown("""
    <div class='page-title'>Executive Summary</div>
    <div class='page-sub'>
        K-Means clustering (k=4) applied to 5,000 clients across loan, deposit,
        and transaction pillars. Log-transform + RobustScaler preprocessing.
        Silhouette score: 0.34.
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<div style='margin-top:24px;'></div>", unsafe_allow_html=True)

    # KPI ROW
    k1, k2, k3, k4 = st.columns(4)
    total_clients  = len(df)
    avg_salary     = df['monthly_salary_amd'].mean()
    total_loans    = df['total_loan_balance'].sum()
    total_deposits = df['total_deposit_balance'].sum()

    for col, label, value, sub, color in [
        (k1, "Total Clients",           f"{total_clients:,}",    "Unique clients in dataset",   "#2E86AB"),
        (k2, "Avg Monthly Salary",      fmt_amd(avg_salary),     "Gross salary, all segments",  "#3BB273"),
        (k3, "Total Loan Portfolio",    fmt_amd(total_loans),    "Sum of all loan balances",    "#E84855"),
        (k4, "Total Deposit Portfolio", fmt_amd(total_deposits), "Sum of all deposit balances", "#F4845F"),
    ]:
        with col:
            st.markdown(f"""
            <div class='kpi-card' style='border-left-color:{color};'>
                <div class='kpi-label'>{label}</div>
                <div class='kpi-value'>{value}</div>
                <div class='kpi-sub'>{sub}</div>
            </div>""", unsafe_allow_html=True)

    # SEGMENT PROFILES
    st.markdown("<div class='section-title'>Customer Segments</div>", unsafe_allow_html=True)
    sc0, sc1 = st.columns(2)
    for i, col in enumerate([sc0, sc1, sc0, sc1]):
        with col:
            count = len(df[df['cluster'] == i])
            pct   = count / len(df) * 100
            st.markdown(f"""
            <div class='seg-card' style='border-left-color:{SEGMENT_COLORS[i]};'>
                <span class='seg-badge' style='background:{SEGMENT_COLORS[i]};'>
                    {SEGMENT_ICONS[i]}&nbsp; Segment {i} &mdash; {count:,} clients ({pct:.0f}%)
                </span>
                <div class='seg-name'>{SEGMENT_NAMES[i]}</div>
                <div class='seg-desc'>{SEGMENT_DESC[i]}</div>
                <div class='seg-strat'>🎯 <strong>Strategy:</strong> {SEGMENT_STRATEGY[i]}</div>
            </div>""", unsafe_allow_html=True)

    # ROW 1: Client distribution + Loan portfolio share
    st.markdown("<div class='section-title'>Segment Overview</div>", unsafe_allow_html=True)
    col_l, col_r = st.columns([3, 2])

    with col_l:
        seg_counts          = df.groupby('cluster').size().reset_index(name='count')
        seg_counts['pct']   = (seg_counts['count'] / len(df) * 100).round(1)
        seg_counts['label'] = seg_counts['cluster'].apply(
            lambda i: f"{SEGMENT_ICONS[i]}  {SEGMENT_NAMES[i]}")
        seg_counts['color'] = seg_counts['cluster'].map(SEGMENT_COLORS)

        fig_bar = go.Figure(go.Bar(
            x=seg_counts['label'],
            y=seg_counts['count'],
            marker_color=seg_counts['color'],
            text=seg_counts.apply(lambda r: f"{r['count']:,}  ({r['pct']}%)", axis=1),
            textposition='outside',
            textfont=dict(size=11),
        ))
        fig_bar.update_layout(
            title=dict(text="Client Count per Segment", font=dict(size=12), x=0),
            plot_bgcolor='white', paper_bgcolor='white',
            margin=dict(t=40, b=10, l=10, r=10), height=320,
            yaxis=dict(showgrid=True, gridcolor='#f1f5f9', title='Clients',
                       titlefont=dict(size=11), tickfont=dict(size=10)),
            xaxis=dict(tickfont=dict(size=10)),
            showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_r:
        loan_by_seg = df.groupby('cluster')['total_loan_balance'].sum()
        fig_pie = go.Figure(go.Pie(
            labels=[f"{SEGMENT_ICONS[i]} {SEGMENT_NAMES[i]}" for i in loan_by_seg.index],
            values=loan_by_seg.values,
            hole=0.55,
            marker_colors=[SEGMENT_COLORS[i] for i in loan_by_seg.index],
            textinfo='percent',
            textfont=dict(size=11),
        ))
        fig_pie.update_layout(
            title=dict(text="Loan Portfolio Share by Segment", font=dict(size=12), x=0),
            annotations=[dict(text='Loan<br>Portfolio', x=0.5, y=0.5,
                              font=dict(size=12, color='#0f172a'), showarrow=False)],
            margin=dict(t=40, b=10, l=10, r=10),
            paper_bgcolor='white', height=320,
            showlegend=True, legend=dict(font=dict(size=9)),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # ROW 2: Avg salary + Overdue rate by employment
    st.markdown("<div class='section-title'>Financial & Risk Profile</div>",
                unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        sal = df.groupby('cluster')['monthly_salary_amd'].mean().reset_index()
        sal['label'] = sal['cluster'].apply(lambda i: f"{SEGMENT_ICONS[i]} Seg {i}")
        sal['color'] = sal['cluster'].map(SEGMENT_COLORS)

        fig_sal = go.Figure(go.Bar(
            x=sal['label'], y=sal['monthly_salary_amd'],
            marker_color=sal['color'],
            text=sal['monthly_salary_amd'].apply(lambda v: f"{v/1e3:.0f}K"),
            textposition='outside', textfont=dict(size=11),
        ))
        fig_sal.update_layout(
            title=dict(text="Average Monthly Salary by Segment", font=dict(size=12), x=0),
            plot_bgcolor='white', paper_bgcolor='white',
            margin=dict(t=40, b=10, l=10, r=10), height=290,
            yaxis=dict(showgrid=True, gridcolor='#f1f5f9',
                       title='AMD', tickfont=dict(size=10)),
            xaxis=dict(tickfont=dict(size=11)), showlegend=False,
        )
        st.plotly_chart(fig_sal, use_container_width=True)

    with col_b:
        ov_emp = df.groupby('employment_status')['is_overdue'].mean().sort_values() * 100
        fig_ov = go.Figure(go.Bar(
            y=ov_emp.index, x=ov_emp.values, orientation='h',
            marker_color='#E84855',
            text=[f"{v:.1f}%" for v in ov_emp.values],
            textposition='outside', textfont=dict(size=10),
        ))
        fig_ov.update_layout(
            title=dict(text="Overdue Rate by Employment Status", font=dict(size=12), x=0),
            plot_bgcolor='white', paper_bgcolor='white',
            margin=dict(t=40, b=10, l=10, r=30), height=290,
            xaxis=dict(showgrid=True, gridcolor='#f1f5f9',
                       title='% Clients with Overdue Loan', tickfont=dict(size=10)),
            yaxis=dict(tickfont=dict(size=10)), showlegend=False,
        )
        st.plotly_chart(fig_ov, use_container_width=True)

    # ROW 3: Avg loan vs deposit balance
    st.markdown("<div class='section-title'>Balance Comparison by Segment</div>",
                unsafe_allow_html=True)

    bal = df.groupby('cluster')[['total_loan_balance', 'total_deposit_balance']].mean().reset_index()
    fig_bal = go.Figure()
    fig_bal.add_trace(go.Bar(
        x=bal['cluster'].apply(lambda i: f"{SEGMENT_ICONS[i]}  {SEGMENT_NAMES[i]}"),
        y=bal['total_loan_balance'],
        name='Avg Loan Balance', marker_color='#E84855',
        text=bal['total_loan_balance'].apply(lambda v: f"{v/1e6:.1f}M"),
        textposition='outside', textfont=dict(size=10),
    ))
    fig_bal.add_trace(go.Bar(
        x=bal['cluster'].apply(lambda i: f"{SEGMENT_ICONS[i]}  {SEGMENT_NAMES[i]}"),
        y=bal['total_deposit_balance'],
        name='Avg Deposit Balance', marker_color='#2E86AB',
        text=bal['total_deposit_balance'].apply(lambda v: f"{v/1e6:.1f}M"),
        textposition='outside', textfont=dict(size=10),
    ))
    fig_bal.update_layout(
        title=dict(text="Average Loan vs Deposit Balance per Segment",
                   font=dict(size=12), x=0),
        barmode='group', plot_bgcolor='white', paper_bgcolor='white',
        margin=dict(t=40, b=10, l=10, r=10), height=320,
        yaxis=dict(title='AMD', showgrid=True, gridcolor='#f1f5f9',
                   tickfont=dict(size=10)),
        xaxis=dict(tickfont=dict(size=10)),
        legend=dict(font=dict(size=11)),
    )
    st.plotly_chart(fig_bal, use_container_width=True)

    # ROW 4: Transaction frequency box + Product breadth
    st.markdown("<div class='section-title'>Behavioral Landscape</div>",
                unsafe_allow_html=True)
    col_c, col_d = st.columns(2)

    with col_c:
        fig_box = go.Figure()
        for cid in sorted(df['cluster'].unique()):
            fig_box.add_trace(go.Box(
                y=df[df['cluster'] == cid]['transaction_frequency'],
                name=f"{SEGMENT_ICONS[cid]} Seg {cid}",
                marker_color=SEGMENT_COLORS[cid],
                boxmean=True,
            ))
        fig_box.update_layout(
            title=dict(text="Transaction Frequency Distribution by Segment",
                       font=dict(size=12), x=0),
            plot_bgcolor='white', paper_bgcolor='white',
            margin=dict(t=40, b=10, l=10, r=10), height=300,
            yaxis=dict(title='Transaction Frequency', showgrid=True,
                       gridcolor='#f1f5f9'),
            showlegend=False,
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with col_d:
        pb_colors   = {0: '#bfdbfe', 1: '#60a5fa', 2: '#2E86AB', 3: '#1e3a5f'}
        breadth_seg = (df.groupby(['cluster', 'product_breadth'])
                       .size().reset_index(name='count'))
        fig_pb = go.Figure()
        for pb in sorted(breadth_seg['product_breadth'].unique()):
            sub = breadth_seg[breadth_seg['product_breadth'] == pb]
            fig_pb.add_trace(go.Bar(
                x=sub['cluster'].apply(lambda i: f"{SEGMENT_ICONS[i]} Seg {i}"),
                y=sub['count'],
                name=f"{int(pb)} Product{'s' if pb != 1 else ''}",
                marker_color=pb_colors.get(int(pb), '#aaa'),
            ))
        fig_pb.update_layout(
            title=dict(text="Product Breadth Composition per Segment",
                       font=dict(size=12), x=0),
            barmode='stack', plot_bgcolor='white', paper_bgcolor='white',
            margin=dict(t=40, b=10, l=10, r=10), height=300,
            yaxis=dict(title='Clients', showgrid=True, gridcolor='#f1f5f9'),
            legend=dict(font=dict(size=10)),
        )
        st.plotly_chart(fig_pb, use_container_width=True)

    # SEGMENT CHARACTERISTICS TABLE
    st.markdown("<div class='section-title'>Segment Characteristics Table</div>",
                unsafe_allow_html=True)

    profile_cols   = ['monthly_salary_amd', 'total_loan_balance', 'total_deposit_balance',
                      'transaction_frequency', 'product_breadth', 'days_since_last_trans']
    profile_labels = ['Avg Salary (AMD)', 'Avg Loan Balance', 'Avg Deposit Balance',
                      'Avg Txn Frequency', 'Avg Product Breadth', 'Avg Days Since Last Txn']

    summary = df.groupby('cluster')[profile_cols].mean().round(0).copy()
    summary.index = [f"{SEGMENT_ICONS[i]}  {SEGMENT_NAMES[i]}" for i in summary.index]
    summary.columns = profile_labels

    for c in ['Avg Salary (AMD)', 'Avg Loan Balance', 'Avg Deposit Balance']:
        summary[c] = summary[c].apply(
            lambda x: f"{float(x)/1e6:.2f}M" if float(x) >= 1e6 else f"{float(x):,.0f}")
    summary['Avg Txn Frequency']       = summary['Avg Txn Frequency'].apply(
        lambda x: f"{int(float(x)):,}")
    summary['Avg Product Breadth']     = summary['Avg Product Breadth'].apply(
        lambda x: f"{float(x):.1f}")
    summary['Avg Days Since Last Txn'] = summary['Avg Days Since Last Txn'].apply(
        lambda x: f"{int(float(x)):,}")

    st.dataframe(summary, use_container_width=True)


# PAGE 2 CLIENT LOOKUP
elif "Client Lookup" in page:
    st.markdown("""
    <div class='page-title'>Client Lookup</div>
    <div class='page-sub'>Search any client by ID to view their individual segmentation profile.</div>
    """, unsafe_allow_html=True)
    st.markdown("<div style='margin-top:24px;'></div>", unsafe_allow_html=True)

    all_ids     = sorted(df['client_id'].unique())
    selected_id = st.selectbox("Select Client ID", all_ids, index=0)

    client     = df[df['client_id'] == selected_id].iloc[0]
    cluster_id = int(client['cluster'])
    seg_name   = SEGMENT_NAMES[cluster_id]
    seg_color  = SEGMENT_COLORS[cluster_id]
    seg_icon   = SEGMENT_ICONS[cluster_id]

    # PROFILE HEADER
    st.markdown(f"""
    <div class='profile-header'>
        <div class='profile-id'>CLIENT ID</div>
        <div class='profile-name'>{selected_id}</div>
        <div>
            <span style='background:{seg_color}; padding:5px 16px; border-radius:20px;
                         font-size:0.85rem; font-weight:600; color:white;'>
                {seg_icon}&nbsp; {seg_name}
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # DEMOGRAPHIC TILES
    st.markdown("<div class='section-title'>Demographics</div>", unsafe_allow_html=True)
    d1, d2, d3, d4 = st.columns(4)
    for col, label, val in [
        (d1, "Age",        f"{int(client.get('age', 0))} yrs"),
        (d2, "Gender",     str(client.get('gender', 'N/A'))),
        (d3, "Region",     str(client.get('region', 'N/A'))),
        (d4, "Employment", str(client.get('employment_status', 'N/A'))),
    ]:
        with col:
            st.markdown(f"""
            <div class='metric-tile'>
                <div class='metric-tile-label'>{label}</div>
                <div class='metric-tile-val'>{val}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='margin-top:20px;'></div>", unsafe_allow_html=True)

    # FINANCIAL TILES
    st.markdown("<div class='section-title'>Financial Health</div>", unsafe_allow_html=True)
    f1, f2, f3, f4 = st.columns(4)

    salary  = float(client.get('monthly_salary_amd', 0))
    loans   = float(client.get('total_loan_balance', 0))
    deps    = float(client.get('total_deposit_balance', 0))
    net_pos = deps - loans

    for col, label, val, color in [
        (f1, "Monthly Salary",     fmt_amd(salary),  "#3BB273"),
        (f2, "Total Loan Balance", fmt_amd(loans),   "#E84855"),
        (f3, "Total Deposit Bal.", fmt_amd(deps),    "#2E86AB"),
        (f4, "Net Position (D−L)", fmt_amd(net_pos), "#3BB273" if net_pos >= 0 else "#E84855"),
    ]:
        with col:
            st.markdown(f"""
            <div class='metric-tile' style='border-top:3px solid {color};'>
                <div class='metric-tile-label'>{label}</div>
                <div class='metric-tile-val' style='color:{color};'>{val}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='margin-top:20px;'></div>", unsafe_allow_html=True)

    # LOAN VS DEPOSIT CHART + BEHAVIORAL METRICS
    col_chart, col_behav = st.columns([3, 2])

    with col_chart:
        st.markdown("<div class='section-title'>Loan vs. Deposit Balance</div>",
                    unsafe_allow_html=True)
        fig_ld = go.Figure(go.Bar(
            x=['Loan Balance', 'Deposit Balance'],
            y=[loans, deps],
            marker_color=["#E84855", "#2E86AB"],
            text=[fmt_amd(loans), fmt_amd(deps)],
            textposition='outside',
            width=0.4,
        ))
        fig_ld.update_layout(
            plot_bgcolor='white', paper_bgcolor='white',
            margin=dict(t=20, b=10, l=10, r=10), height=260,
            yaxis=dict(showgrid=True, gridcolor='#f1f5f9', tickfont=dict(size=10)),
            xaxis=dict(tickfont=dict(size=12)),
            showlegend=False,
        )
        st.plotly_chart(fig_ld, use_container_width=True)

    with col_behav:
        st.markdown("<div class='section-title'>Behavioral Metrics</div>",
                    unsafe_allow_html=True)
        behav = {
            "Transaction Frequency":  client.get('transaction_frequency', 0),
            "Merchant Diversity":     client.get('merchant_diversity', 0),
            "Product Breadth":        client.get('product_breadth', 0),
            "Days Since Last Txn":    client.get('days_since_last_trans', 0),
            "Loan Count":             client.get('loan_count', 0),
            "Deposit Count":          client.get('deposit_count', 0),
            "Account Tenure (days)":  client.get('account_tenure_days', 0),
        }
        for label, val in behav.items():
            try:
                display_val = f"{int(float(val)):,}"
            except (TypeError, ValueError):
                display_val = str(val)
            st.markdown(f"""
            <div class='behav-row'>
                <span class='behav-label'>{label}</span>
                <span class='behav-val'>{display_val}</span>
            </div>""", unsafe_allow_html=True)

    # OVERDUE ALERT + SEGMENT CONTEXT
    st.markdown("<div style='margin-top:20px;'></div>", unsafe_allow_html=True)
    al, sc = st.columns(2)

    with al:
        st.markdown("<div class='section-title'>Loan Status</div>", unsafe_allow_html=True)
        if float(client.get('is_overdue', 0)) > 0:
            st.warning("⚠️ This client has an **OVERDUE** loan.")
        else:
            st.success("✅ No overdue loan records.")

    with sc:
        st.markdown("<div class='section-title'>Segment Context</div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class='seg-card' style='border-left-color:{seg_color}; margin-top:0;'>
            <span class='seg-badge' style='background:{seg_color};'>
                {seg_icon}&nbsp; {seg_name}
            </span>
            <div class='seg-desc'>{SEGMENT_DESC[cluster_id]}</div>
            <div class='seg-strat'>🎯 <strong>Strategy:</strong> {SEGMENT_STRATEGY[cluster_id]}</div>
        </div>""", unsafe_allow_html=True)


# PAGE 3 SEGMENT MIGRATION
else:
    st.markdown("""
    <div class='page-title'>Segment Migration</div>
    <div class='page-sub'>
        Track how customers move between segments across scoring periods.
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<div style='margin-top:24px;'></div>", unsafe_allow_html=True)

    OUTPUTS_DIR = BASE_DIR / "outputs"

    # Scan outputs/ for transition matrix files
    if os.path.isdir(OUTPUTS_DIR):
        _trans_files = sorted([
            os.path.join(OUTPUTS_DIR, f)
            for f in os.listdir(OUTPUTS_DIR)
            if f.startswith("transition_matrix_") and f.endswith(".csv")
        ])
    else:
        _trans_files = []

    if not _trans_files:
        st.info(
            "**No migration data found.**\n\n"
            "Run `src/run_segmentation.py` with a `--previous_segments` argument "
            "to generate migration tracking data.\n\n"
            "**Example:**\n"
            "```\n"
            "python src/run_segmentation.py \\\n"
            "    --new_data data/new_customers.csv \\\n"
            "    --previous_segments outputs/final_customer_segments.csv \\\n"
            "    --period_label 2024-Q2\n"
            "```"
        )
    else:
        # ── Period selector ────────────────────────────────────────────────
        _period_map = {
            os.path.basename(f).replace("transition_matrix_", "").replace(".csv", ""): f
            for f in _trans_files
        }
        selected_period = st.selectbox(
            "Select Period",
            options=list(_period_map.keys()),
            index=len(_period_map) - 1,   # default to most recent
        )

        try:
            df_transition = pd.read_csv(_period_map[selected_period], index_col=0)
        except Exception as _exc:
            st.error(f"Could not load transition matrix: {_exc}")
            st.stop()

        # Short axis labels — strip the leading "N: " segment-id prefix
        _axis_labels = [
            name.split(": ", 1)[-1] if ": " in name else name
            for name in df_transition.index.tolist()
        ]

        # ── TRANSITION HEATMAP ─────────────────────────────────────────────
        st.markdown(
            "<div class='section-title'>Transition Matrix</div>",
            unsafe_allow_html=True,
        )

        _z      = df_transition.values.astype(float)
        _n_segs = len(_z)

        # Diagonal (stable clients) → grey; off-diagonal (movers) → blue
        _z_stable = np.full((_n_segs, _n_segs), np.nan)
        _z_movers = _z.copy()
        for _i in range(_n_segs):
            _z_stable[_i, _i] = _z[_i, _i]
            _z_movers[_i, _i] = np.nan

        def _cell_text(mat):
            return [
                [
                    f"{int(mat[_r][_c]):,}" if not np.isnan(mat[_r][_c]) else ""
                    for _c in range(_n_segs)
                ]
                for _r in range(_n_segs)
            ]

        fig_hm = go.Figure()

        fig_hm.add_trace(go.Heatmap(
            z=_z_stable,
            x=_axis_labels, y=_axis_labels,
            colorscale=[[0, "#e2e8f0"], [1, "#94a3b8"]],
            showscale=False,
            text=_cell_text(_z_stable),
            texttemplate="%{text}",
            hovertemplate="<b>Unchanged</b><br>%{y}<br>Clients: %{z:,}<extra></extra>",
            zmin=0, zmax=max(1, float(np.nanmax(_z_stable))),
        ))
        fig_hm.add_trace(go.Heatmap(
            z=_z_movers,
            x=_axis_labels, y=_axis_labels,
            colorscale="Blues",
            showscale=True,
            text=_cell_text(_z_movers),
            texttemplate="%{text}",
            hovertemplate="<b>From:</b> %{y}<br><b>To:</b> %{x}<br>Clients: %{z:,}<extra></extra>",
            colorbar=dict(title="Movers", thickness=14, len=0.75, x=1.01),
            zmin=0,
        ))

        fig_hm.update_layout(
            title=dict(
                text=f"Segment Transition Matrix — {selected_period}",
                font=dict(size=13), x=0,
            ),
            xaxis=dict(
                title="Current Segment", tickangle=-20,
                tickfont=dict(size=9.5), side="bottom",
            ),
            yaxis=dict(
                title="Previous Segment", autorange="reversed",
                tickfont=dict(size=9.5),
            ),
            plot_bgcolor="white", paper_bgcolor="white",
            margin=dict(t=50, b=90, l=10, r=90),
            height=430,
        )
        st.plotly_chart(fig_hm, use_container_width=True)

        # ── SANKEY DIAGRAM ─────────────────────────────────────────────────
        st.markdown(
            "<div class='section-title'>Client Flow</div>",
            unsafe_allow_html=True,
        )

        def _hex_rgba(hex_color, alpha=0.45):
            _h = hex_color.lstrip("#")
            _r, _g, _b = int(_h[0:2], 16), int(_h[2:4], 16), int(_h[4:6], 16)
            return f"rgba({_r},{_g},{_b},{alpha})"

        # Map row/column position to segment integer ID via the "N: Name" prefix
        _prev_ids = [int(name.split(":")[0]) for name in df_transition.index]
        _curr_ids = [int(name.split(":")[0]) for name in df_transition.columns]

        _node_labels = (
            [f"Previous: {SEGMENT_NAMES[i]}" for i in _prev_ids]
            + [f"Current: {SEGMENT_NAMES[i]}"  for i in _curr_ids]
        )
        _node_colors = (
            [SEGMENT_COLORS[i] for i in _prev_ids]
            + [SEGMENT_COLORS[i] for i in _curr_ids]
        )

        _sources, _targets, _flow_values, _link_colors = [], [], [], []
        for _i in range(len(_prev_ids)):
            for _j in range(len(_curr_ids)):
                _count = int(df_transition.iloc[_i, _j])
                if _count > 0:
                    _sources.append(_i)
                    _targets.append(len(_prev_ids) + _j)
                    _flow_values.append(_count)
                    _link_colors.append(_hex_rgba(SEGMENT_COLORS[_prev_ids[_i]]))

        if _sources:
            fig_sankey = go.Figure(go.Sankey(
                arrangement="snap",
                node=dict(
                    label=_node_labels,
                    color=_node_colors,
                    pad=20,
                    thickness=20,
                    line=dict(color="white", width=0.5),
                ),
                link=dict(
                    source=_sources,
                    target=_targets,
                    value=_flow_values,
                    color=_link_colors,
                    hovertemplate=(
                        "%{source.label}  →  %{target.label}"
                        "<br>%{value:,} clients<extra></extra>"
                    ),
                ),
            ))
            fig_sankey.update_layout(
                title=dict(
                    text=f"Client Flow Between Segments — {selected_period}",
                    font=dict(size=13), x=0,
                ),
                paper_bgcolor="white",
                margin=dict(t=50, b=20, l=10, r=10),
                height=460,
                font=dict(size=11),
            )
            st.plotly_chart(fig_sankey, use_container_width=True)
        else:
            st.info(
                "No segment changes recorded — all matched clients "
                "remained in the same segment."
            )

        # ── MOVERS SUMMARY ─────────────────────────────────────────────────
        _movers_path = os.path.join(OUTPUTS_DIR, f"movers_{selected_period}.csv")
        if os.path.exists(_movers_path):

            st.markdown(
                "<div class='section-title'>Movers Detail</div>",
                unsafe_allow_html=True,
            )

            try:
                df_movers = pd.read_csv(_movers_path)
            except Exception as _exc:
                st.warning(f"Could not load movers file: {_exc}")
            else:
                _total_matched = int(df_transition.values.sum())
                _n_movers      = len(df_movers)
                _pct_movers    = (
                    _n_movers / _total_matched * 100 if _total_matched > 0 else 0.0
                )

                # KPI tiles
                _mk1, _mk2, _mk3 = st.columns(3)
                for _col, _label, _value, _sub, _color in [
                    (_mk1, "Total Movers",
                     f"{_n_movers:,}",
                     "Clients who changed segment", "#2E86AB"),
                    (_mk2, "% of Matched",
                     f"{_pct_movers:.1f}%",
                     f"Out of {_total_matched:,} matched clients", "#F4845F"),
                    (_mk3, "Stable Clients",
                     f"{_total_matched - _n_movers:,}",
                     "Clients who stayed in segment", "#3BB273"),
                ]:
                    with _col:
                        st.markdown(f"""
                        <div class='kpi-card' style='border-left-color:{_color};'>
                            <div class='kpi-label'>{_label}</div>
                            <div class='kpi-value'>{_value}</div>
                            <div class='kpi-sub'>{_sub}</div>
                        </div>""", unsafe_allow_html=True)

                st.markdown(
                    "<div style='margin-top:20px;'></div>", unsafe_allow_html=True
                )

                if not df_movers.empty:
                    # Top transitions bar chart
                    _trans_col = (
                        df_movers["previous_segment_name"]
                        + "  →  "
                        + df_movers["current_segment_name"]
                    )
                    _top_counts = _trans_col.value_counts().head(8)
                    _top_trans  = pd.DataFrame({
                        "transition": _top_counts.index,
                        "count":      _top_counts.values,
                    }).sort_values("count")

                    fig_bar_mv = go.Figure(go.Bar(
                        x=_top_trans["count"],
                        y=_top_trans["transition"],
                        orientation="h",
                        marker_color=C_BLUE,
                        text=_top_trans["count"].apply(lambda v: f"{v:,}"),
                        textposition="outside",
                        textfont=dict(size=10),
                    ))
                    fig_bar_mv.update_layout(
                        title=dict(
                            text="Top Transitions by Volume",
                            font=dict(size=12), x=0,
                        ),
                        plot_bgcolor="white", paper_bgcolor="white",
                        margin=dict(t=40, b=10, l=10, r=60),
                        height=min(80 + len(_top_trans) * 44, 440),
                        xaxis=dict(
                            title="Clients",
                            showgrid=True, gridcolor="#f1f5f9",
                            tickfont=dict(size=10),
                        ),
                        yaxis=dict(tickfont=dict(size=10)),
                        showlegend=False,
                    )
                    st.plotly_chart(fig_bar_mv, use_container_width=True)

                st.markdown(
                    "<div class='section-title'>Movers List</div>",
                    unsafe_allow_html=True,
                )
                st.dataframe(df_movers, use_container_width=True, hide_index=True)
