"""
Credit Card Authorization Dashboard
-----------------------------------
Exploratory dashboard for the `trans_crd_authrztn` feature group: 250K debit/credit
card authorization records with fraud risk scores, velocity features, and rich
transaction metadata.
"""
import hopsworks
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------------------------------- #
# Page setup + Hopsworks theming
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Card Authorization Dashboard", layout="wide")

sns.set_theme(style="darkgrid")
HW_GREEN = "#1EB182"
PALETTE = ["#1EB182", "#4C9BE8", "#E8804C", "#C45CE8", "#E8C84C", "#E85C7A", "#5CE8C8"]

# matplotlib styling to blend with the dark Streamlit theme
plt.rcParams.update({
    "figure.facecolor": "#0E1117",
    "axes.facecolor": "#1A1F2B",
    "savefig.facecolor": "#0E1117",
    "text.color": "#FAFAFA",
    "axes.labelcolor": "#FAFAFA",
    "xtick.color": "#FAFAFA",
    "ytick.color": "#FAFAFA",
    "axes.edgecolor": "#3A4151",
    "grid.color": "#2A3140",
    "axes.titlecolor": "#FAFAFA",
})

st.markdown(
    """
    <style>
      .hw-band {background:linear-gradient(90deg,#0E1117,#1A1F2B);
                border-left:6px solid #1EB182; padding:0.75rem 1rem;
                border-radius:6px; margin-bottom:1rem;}
      .hw-band h1 {color:#FAFAFA; margin:0; font-size:1.4rem;}
      .hw-band p  {color:#9AA4B2; margin:0.2rem 0 0 0; font-size:0.85rem;}
      div[data-testid="stMetricValue"] {color:#1EB182;}
    </style>
    <div class="hw-band">
      <h1>⬡ Credit Card Authorization Dashboard</h1>
      <p>Exploratory analysis of the <code>trans_crd_authrztn</code> feature group</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Data access
# --------------------------------------------------------------------------- #
@st.cache_resource
def get_feature_store():
    project = hopsworks.login()
    return project.get_feature_store()


@st.cache_data(ttl=600, show_spinner="Loading authorization data from the feature store…")
def load_data():
    fs = get_feature_store()
    fg = fs.get_feature_group("trans_crd_authrztn", version=1)
    df = fg.read(dataframe_type="pandas")
    # Normalise the transaction timestamp
    if "trans_dt" in df.columns:
        df["trans_dt"] = pd.to_datetime(df["trans_dt"], errors="coerce")
    return df


df = load_data()

# Helper handles for column groups -----------------------------------------
NUMERIC_FEATURES = {
    "trans_amt": "Transaction amount (USD)",
    "vaa_adv_auth_risk_scr": "Visa Advanced Auth risk score",
    "trans_curr_frd_falcon_scr": "Falcon fraud score",
    "v24_hr_trans_cnt": "24h transaction count",
    "v24_hr_mrch_ctgy_trans_cnt": "24h merchant-category txn count",
    "v24_hr_mrch_ctgy_trans_amt": "24h merchant-category txn amount",
    "v48_hr_csh_auth_vlcty_amt": "48h cash auth velocity (USD)",
    "mrch_zip_cd_trvl_distance": "Merchant travel distance (mi)",
    "crd_acct_age": "Card account age (days)",
    "curr_plstc_iss_dt_to_trans_dt_days_diff": "Days since plastic issued",
    "lst_mbl_add_dt_to_trans_dt_days_diff": "Days since last mobile-wallet add",
}
NUMERIC_FEATURES = {k: v for k, v in NUMERIC_FEATURES.items() if k in df.columns}

CATEGORICAL_FEATURES = {
    "trans_auth_ntwrk_id": "Debit network",
    "dcfm_drvd_trans_entry_typ_code": "Card entry type",
    "dfnse_edge_trans_decsn_typ_code": "Defense Edge decision",
    "auth_rgn_id": "Authorization region",
    "src_syst_trans_code": "Transaction type code",
    "cvv2_vldn_output_code": "CVV2 validation result",
    "cvv_vrfcn_rslt_code": "CVV verification result",
    "ecom_trans_sec_lvl_typ_code": "E-com security level",
    "v3ds_prtcl_ver_code": "3-D Secure version",
    "frd_detctn_non_montry_trans_prmtd_code": "Non-monetary fraud code",
    "trnsnt_data_queue_flg": "Queued for review (Y/N)",
    "frd_strtgy_id": "Fraud strategy ID",
}
CATEGORICAL_FEATURES = {k: v for k, v in CATEGORICAL_FEATURES.items() if k in df.columns}

ENTRY_TYPE_LABELS = {
    "01": "Manual", "02": "Swipe", "05": "Chip", "07": "Contactless",
    "09": "E-commerce", "80": "Token", "81": "Token", "90": "Magstripe",
}
DECISION_LABELS = {"A": "Approved", "D": "Declined", "R": "Referred"}

# --------------------------------------------------------------------------- #
# Sidebar filters
# --------------------------------------------------------------------------- #
st.sidebar.header("Filters")

fdf = df.copy()

if "trans_auth_ntwrk_id" in df.columns:
    nets = sorted(df["trans_auth_ntwrk_id"].dropna().unique().tolist())
    pick = st.sidebar.multiselect("Debit network", nets, default=nets)
    if pick:
        fdf = fdf[fdf["trans_auth_ntwrk_id"].isin(pick)]

if "auth_rgn_id" in df.columns:
    regions = sorted(df["auth_rgn_id"].dropna().unique().tolist())
    pick = st.sidebar.multiselect("Region", regions, default=regions)
    if pick:
        fdf = fdf[fdf["auth_rgn_id"].isin(pick)]

if "trans_amt" in df.columns:
    amax = float(df["trans_amt"].max())
    lo, hi = st.sidebar.slider(
        "Transaction amount (USD)", 0.0, amax, (0.0, amax), step=10.0
    )
    fdf = fdf[(fdf["trans_amt"] >= lo) & (fdf["trans_amt"] <= hi)]

st.sidebar.caption(f"**{len(fdf):,}** of {len(df):,} rows match the current filters.")

if fdf.empty:
    st.warning("No rows match the current filters — relax them in the sidebar.")
    st.stop()

# Fraud-risk flag derived from the Falcon score for downstream breakdowns
RISK_COL = "trans_curr_frd_falcon_scr"
if RISK_COL in fdf.columns:
    fdf = fdf.assign(high_risk=fdf[RISK_COL] >= 500)

# --------------------------------------------------------------------------- #
# KPI header
# --------------------------------------------------------------------------- #
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Authorizations", f"{len(fdf):,}")
if "trans_amt" in fdf.columns:
    c2.metric("Total volume", f"${fdf['trans_amt'].sum()/1e6:.1f}M")
    c3.metric("Avg ticket", f"${fdf['trans_amt'].mean():.2f}")
if RISK_COL in fdf.columns:
    c4.metric("Avg Falcon score", f"{fdf[RISK_COL].mean():.0f}")
    c5.metric("High-risk (≥500)", f"{fdf['high_risk'].mean()*100:.1f}%")

st.divider()

# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
tab_over, tab_risk, tab_cat, tab_vel, tab_corr, tab_data = st.tabs(
    ["📊 Distributions", "🚨 Fraud Risk", "🏷️ Categoricals",
     "⚡ Velocity & Time", "🔗 Correlations", "🔎 Data"]
)


def show(fig):
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# TAB 1 — Distributions of numeric features
# --------------------------------------------------------------------------- #
with tab_over:
    st.subheader("Numeric feature distributions")

    col = st.selectbox(
        "Feature", list(NUMERIC_FEATURES.keys()),
        format_func=lambda c: NUMERIC_FEATURES[c], key="dist_col",
    )
    clip = st.checkbox("Clip to 1st–99th percentile (hide outliers)", value=True)

    series = fdf[col].dropna()
    if clip and len(series) > 100:
        lo, hi = series.quantile(0.01), series.quantile(0.99)
        series = series[(series >= lo) & (series <= hi)]

    cc1, cc2 = st.columns(2)
    with cc1:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(series, bins=50, color=HW_GREEN, ax=ax, kde=True)
        ax.set_title(f"Histogram — {NUMERIC_FEATURES[col]}")
        ax.set_xlabel(NUMERIC_FEATURES[col])
        show(fig)
    with cc2:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(x=series, color=HW_GREEN, ax=ax)
        ax.set_title(f"Box plot — {NUMERIC_FEATURES[col]}")
        ax.set_xlabel(NUMERIC_FEATURES[col])
        show(fig)

    st.markdown("##### Summary statistics")
    st.dataframe(
        fdf[list(NUMERIC_FEATURES.keys())].describe().T.style.format("{:.2f}"),
        use_container_width=True,
    )

# --------------------------------------------------------------------------- #
# TAB 2 — Fraud-risk analysis
# --------------------------------------------------------------------------- #
with tab_risk:
    st.subheader("Fraud-risk score analysis")

    score_cols = [c for c in ["trans_curr_frd_falcon_scr", "vaa_adv_auth_risk_scr"]
                  if c in fdf.columns]

    cc1, cc2 = st.columns(2)
    for ax_target, scol in zip([cc1, cc2], score_cols):
        with ax_target:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.histplot(fdf[scol].dropna(), bins=50, color=HW_GREEN, ax=ax)
            ax.axvline(500, color="#E85C7A", ls="--", lw=1.5, label="high-risk ≥ 500")
            ax.set_title(NUMERIC_FEATURES.get(scol, scol))
            ax.set_xlabel("score")
            ax.legend()
            show(fig)

    if len(score_cols) == 2:
        st.markdown("##### Falcon vs. Visa risk score")
        samp = fdf[score_cols].dropna()
        if len(samp) > 8000:
            samp = samp.sample(8000, random_state=0)
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.scatterplot(data=samp, x=score_cols[1], y=score_cols[0],
                        s=8, alpha=0.3, color=HW_GREEN, ax=ax)
        ax.set_xlabel("Visa Advanced Auth risk score")
        ax.set_ylabel("Falcon fraud score")
        ax.set_title("Agreement between the two risk models")
        show(fig)

    # Risk rate by decision & by network
    st.markdown("##### High-risk share across segments")
    seg_cols = [c for c in ["dfnse_edge_trans_decsn_typ_code", "trans_auth_ntwrk_id",
                            "auth_rgn_id", "dcfm_drvd_trans_entry_typ_code"]
                if c in fdf.columns and "high_risk" in fdf.columns]
    seg = st.selectbox(
        "Break down high-risk rate by",
        seg_cols, format_func=lambda c: CATEGORICAL_FEATURES.get(c, c), key="risk_seg",
    )
    rate = (fdf.groupby(seg)["high_risk"].mean() * 100).sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(x=rate.index.astype(str), y=rate.values, color=HW_GREEN, ax=ax)
    ax.set_ylabel("% high-risk (Falcon ≥ 500)")
    ax.set_xlabel(CATEGORICAL_FEATURES.get(seg, seg))
    ax.set_title(f"High-risk rate by {CATEGORICAL_FEATURES.get(seg, seg)}")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    show(fig)

    # Amount vs risk, colored by decision
    if {"trans_amt", RISK_COL, "dfnse_edge_trans_decsn_typ_code"}.issubset(fdf.columns):
        st.markdown("##### Amount vs. Falcon score by decision")
        samp = fdf[["trans_amt", RISK_COL, "dfnse_edge_trans_decsn_typ_code"]].dropna()
        if len(samp) > 8000:
            samp = samp.sample(8000, random_state=0)
        samp = samp.assign(
            decision=samp["dfnse_edge_trans_decsn_typ_code"].map(DECISION_LABELS).fillna(
                samp["dfnse_edge_trans_decsn_typ_code"])
        )
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(data=samp, x="trans_amt", y=RISK_COL, hue="decision",
                        s=10, alpha=0.4, palette=PALETTE, ax=ax)
        ax.set_xlabel("Transaction amount (USD)")
        ax.set_ylabel("Falcon fraud score")
        ax.set_title("Transaction amount vs. fraud score")
        show(fig)

# --------------------------------------------------------------------------- #
# TAB 3 — Categorical breakdowns
# --------------------------------------------------------------------------- #
with tab_cat:
    st.subheader("Categorical feature breakdowns")

    cat = st.selectbox(
        "Feature", list(CATEGORICAL_FEATURES.keys()),
        format_func=lambda c: CATEGORICAL_FEATURES[c], key="cat_col",
    )
    metric = st.radio("Show", ["Count", "Total amount (USD)", "Avg amount (USD)"],
                      horizontal=True)

    vc = fdf[cat].fillna("(null)").astype(str)
    if cat == "dcfm_drvd_trans_entry_typ_code":
        vc = vc.map(lambda v: f"{v} · {ENTRY_TYPE_LABELS.get(v, '')}".strip(" ·"))
    elif cat == "dfnse_edge_trans_decsn_typ_code":
        vc = vc.map(lambda v: DECISION_LABELS.get(v.strip(), v))

    work = fdf.assign(_cat=vc)
    if metric == "Count":
        agg = work["_cat"].value_counts().head(20)
    elif metric == "Total amount (USD)":
        agg = work.groupby("_cat")["trans_amt"].sum().sort_values(ascending=False).head(20)
    else:
        agg = work.groupby("_cat")["trans_amt"].mean().sort_values(ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(9, max(4, 0.4 * len(agg))))
    sns.barplot(y=agg.index.astype(str), x=agg.values, color=HW_GREEN, ax=ax, orient="h")
    ax.set_xlabel(metric)
    ax.set_ylabel(CATEGORICAL_FEATURES.get(cat, cat))
    ax.set_title(f"{metric} by {CATEGORICAL_FEATURES.get(cat, cat)}")
    show(fig)

    # Top merchants and MCC codes side by side
    cc1, cc2 = st.columns(2)
    if "trans_mrch_nm" in fdf.columns:
        with cc1:
            st.markdown("##### Top 15 merchants by volume")
            top = fdf.groupby("trans_mrch_nm")["trans_amt"].sum().sort_values(
                ascending=False).head(15)
            fig, ax = plt.subplots(figsize=(6, 6))
            sns.barplot(y=top.index.astype(str), x=top.values, color="#4C9BE8",
                        ax=ax, orient="h")
            ax.set_xlabel("Total amount (USD)")
            ax.set_ylabel("")
            show(fig)
    if "mrch_ind_clsfcn_code" in fdf.columns:
        with cc2:
            st.markdown("##### Top 15 merchant category (MCC) codes")
            top = fdf["mrch_ind_clsfcn_code"].fillna("(null)").value_counts().head(15)
            fig, ax = plt.subplots(figsize=(6, 6))
            sns.barplot(y=top.index.astype(str), x=top.values, color="#E8804C",
                        ax=ax, orient="h")
            ax.set_xlabel("Authorizations")
            ax.set_ylabel("")
            show(fig)

# --------------------------------------------------------------------------- #
# TAB 4 — Velocity & time
# --------------------------------------------------------------------------- #
with tab_vel:
    st.subheader("Velocity & temporal patterns")

    if "trans_dt" in fdf.columns and fdf["trans_dt"].notna().any():
        tdf = fdf.dropna(subset=["trans_dt"]).copy()
        tdf["date"] = tdf["trans_dt"].dt.date
        tdf["hour"] = tdf["trans_dt"].dt.hour

        st.markdown("##### Authorizations over time")
        daily = tdf.groupby("date").size()
        fig, ax = plt.subplots(figsize=(11, 3.5))
        ax.plot(daily.index, daily.values, color=HW_GREEN, lw=1.5)
        ax.fill_between(daily.index, daily.values, color=HW_GREEN, alpha=0.2)
        ax.set_ylabel("Authorizations / day")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        show(fig)

        cc1, cc2 = st.columns(2)
        with cc1:
            st.markdown("##### Authorizations by hour of day")
            hourly = tdf.groupby("hour").size().reindex(range(24), fill_value=0)
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.barplot(x=hourly.index, y=hourly.values, color=HW_GREEN, ax=ax)
            ax.set_xlabel("Hour of day")
            ax.set_ylabel("Authorizations")
            show(fig)
        with cc2:
            if "high_risk" in tdf.columns:
                st.markdown("##### High-risk rate by hour of day")
                hr = tdf.groupby("hour")["high_risk"].mean().reindex(
                    range(24), fill_value=0) * 100
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.barplot(x=hr.index, y=hr.values, color="#E85C7A", ax=ax)
                ax.set_xlabel("Hour of day")
                ax.set_ylabel("% high-risk")
                show(fig)
    else:
        st.info("No usable `trans_dt` timestamps available for temporal charts.")

    st.markdown("##### Velocity feature distributions")
    vel_cols = [c for c in ["v24_hr_trans_cnt", "v24_hr_mrch_ctgy_trans_cnt",
                            "v24_hr_mrch_ctgy_trans_amt", "v48_hr_csh_auth_vlcty_amt"]
                if c in fdf.columns]
    cols = st.columns(2)
    for i, vc_col in enumerate(vel_cols):
        with cols[i % 2]:
            s = fdf[vc_col].dropna()
            s = s[s <= s.quantile(0.99)] if len(s) > 100 else s
            fig, ax = plt.subplots(figsize=(6, 3.5))
            sns.histplot(s, bins=30, color=PALETTE[i % len(PALETTE)], ax=ax)
            ax.set_title(NUMERIC_FEATURES.get(vc_col, vc_col), fontsize=10)
            ax.set_xlabel("")
            show(fig)

# --------------------------------------------------------------------------- #
# TAB 5 — Correlations
# --------------------------------------------------------------------------- #
with tab_corr:
    st.subheader("Correlation between numeric features")
    num = fdf[list(NUMERIC_FEATURES.keys())].select_dtypes("number")
    # drop the synthetic id column if present
    num = num.drop(columns=[c for c in ["trans_id"] if c in num.columns], errors="ignore")
    corr = num.corr()
    labels = [NUMERIC_FEATURES.get(c, c) for c in corr.columns]
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="mako", center=0,
                xticklabels=labels, yticklabels=labels, ax=ax,
                annot_kws={"size": 7}, cbar_kws={"shrink": 0.7})
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    ax.set_title("Pearson correlation matrix")
    show(fig)

    st.markdown("##### Pairwise relationship explorer")
    cc1, cc2 = st.columns(2)
    xkey = cc1.selectbox("X axis", list(NUMERIC_FEATURES.keys()),
                         format_func=lambda c: NUMERIC_FEATURES[c], key="corr_x")
    ykey = cc2.selectbox("Y axis", list(NUMERIC_FEATURES.keys()),
                         index=min(1, len(NUMERIC_FEATURES) - 1),
                         format_func=lambda c: NUMERIC_FEATURES[c], key="corr_y")
    samp = fdf[[xkey, ykey]].dropna()
    if len(samp) > 6000:
        samp = samp.sample(6000, random_state=0)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=samp, x=xkey, y=ykey, s=10, alpha=0.3, color=HW_GREEN, ax=ax)
    ax.set_xlabel(NUMERIC_FEATURES[xkey])
    ax.set_ylabel(NUMERIC_FEATURES[ykey])
    show(fig)

# --------------------------------------------------------------------------- #
# TAB 6 — Raw data
# --------------------------------------------------------------------------- #
with tab_data:
    st.subheader("Sample rows")
    st.dataframe(fdf.head(500), use_container_width=True)
    st.download_button(
        "Download filtered sample (CSV)",
        fdf.head(5000).to_csv(index=False).encode(),
        file_name="trans_crd_authrztn_sample.csv",
        mime="text/csv",
    )
    st.caption(f"Showing up to 500 of {len(fdf):,} filtered rows.")
