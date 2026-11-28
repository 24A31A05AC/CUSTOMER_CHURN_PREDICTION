# ================================================================
# ChurnIQ - Customer Churn Intelligence System
# Complete Streamlit application for IBM Telco Customer Churn
# ================================================================
# Keep this file in the same folder as:
#   WA_Fn-UseC_-Telco-Customer-Churn.csv
#   improved_churn_model.joblib
#   X_train.csv
#   churn_risk_report.csv
#   model_comparison_results.csv (recommended)
#
# Run:
#   streamlit run app.py
# ================================================================

from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------- CONFIG -----------------------------

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_FILE = BASE_DIR / "improved_churn_model.joblib"
X_TRAIN_FILE = BASE_DIR / "X_train.csv"
RISK_FILE = BASE_DIR / "churn_risk_report.csv"
COMPARISON_FILE = BASE_DIR / "model_comparison_results.csv"
THRESHOLD = 0.5242

FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "PaperlessBilling", "MonthlyCharges", "TotalCharges",
    "InternetService_Fiber optic", "InternetService_No",
    "Contract_One year", "Contract_Two year",
    "PaymentMethod_Credit card (automatic)",
    "PaymentMethod_Electronic check", "PaymentMethod_Mailed check",
]

# ----------------------------- STYLE -----------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --navy:#14263f; --blue:#315b86; --teal:#168f89; --ink:#243247; --muted:#718096; --line:#e6ebf1; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
.stApp { background:#f5f7fa; color:#243247; }
[data-testid="stAppViewContainer"] .stMarkdown, [data-testid="stAppViewContainer"] .stText, [data-testid="stAppViewContainer"] label, [data-testid="stAppViewContainer"] p, [data-testid="stAppViewContainer"] li { color:#344256; }
[data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] { color:#64748b; }
[data-testid="stAppViewContainer"] h1, [data-testid="stAppViewContainer"] h2, [data-testid="stAppViewContainer"] h3 { color:#14263f !important; }
[data-testid="stSidebar"] { background:#14263f; }
[data-testid="stSidebar"] * { color:#f4f7fb !important; }
[data-testid="stSidebar"] .stRadio label { padding:7px 4px; }
.block-container { padding-top:1.5rem; padding-bottom:2.5rem; max-width:1500px; }
h1,h2,h3 { font-family:'Manrope',sans-serif !important; color:#14263f; }
h1 { font-weight:800 !important; letter-spacing:-.7px; }
h2 { font-weight:700 !important; }
h3 { font-weight:700 !important; }
div[data-testid="stMetric"] { background:white; border:1px solid #e6ebf1; border-radius:12px; padding:16px 18px; box-shadow:0 2px 8px rgba(20,38,63,.035); }
div[data-testid="stMetricLabel"] { color:#718096; font-weight:600; }
div[data-testid="stMetricValue"] { color:#14263f; font-family:'Manrope',sans-serif; }
div[data-testid="stForm"] { background:white; border:1px solid #e6ebf1; padding:18px; border-radius:12px; }
div[data-testid="stDataFrame"] { border:1px solid #e6ebf1; border-radius:10px; overflow:hidden; }
.stButton button, .stDownloadButton button, button[kind="primary"] { border-radius:8px; font-weight:600; }
hr { border-color:#e6ebf1; }
.small-note { color:#718096; font-size:.88rem; }
.section-kicker { color:#168f89; font-size:.76rem; font-weight:700; letter-spacing:1.3px; text-transform:uppercase; }
.info-card { background:white; border:1px solid #e6ebf1; border-radius:12px; padding:16px 18px; height:100%; }
.info-card h4 { margin:0 0 7px 0; color:#14263f; font-family:'Manrope',sans-serif; }
.info-card p { margin:0; color:#66758a; font-size:.92rem; }
</style>
""", unsafe_allow_html=True)

# ----------------------------- HELPERS ---------------------------

@st.cache_data(show_spinner=False)
def load_csv(path_string):
    return pd.read_csv(path_string)

@st.cache_resource(show_spinner="Loading trained churn model...")
def load_model(path_string):
    return joblib.load(path_string)

def money(value):
    return f"${value:,.2f}"

def pct(value):
    return f"{value:.2f}%"

def find_column(df, candidates):
    lookup = {str(c).strip().lower().replace(" ", "").replace("_", ""): c for c in df.columns}
    for candidate in candidates:
        key = candidate.strip().lower().replace(" ", "").replace("_", "")
        if key in lookup:
            return lookup[key]
    for c in df.columns:
        norm = str(c).lower().replace(" ", "").replace("_", "")
        if any(candidate.lower().replace(" ", "").replace("_", "") in norm for candidate in candidates):
            return c
    return None

def normalize_yes_no(series):
    return series.astype(str).str.strip().str.lower().map(
        {"yes": "Yes", "no": "No", "1": "Yes", "0": "No", "true": "Yes", "false": "No"}
    ).fillna(series.astype(str))

def churn_flag(series):
    return series.astype(str).str.strip().str.lower().map(
        {"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0}
    )

def clean_raw_data(df):
    data = df.copy()
    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
        data["TotalCharges"] = data["TotalCharges"].fillna(data["TotalCharges"].median())
    if "SeniorCitizen" in data.columns:
        data["SeniorCitizen"] = data["SeniorCitizen"].map({0: "No", 1: "Yes"}).fillna(data["SeniorCitizen"].astype(str))
    return data

def churn_summary(df, group_col):
    tmp = df[[group_col, "_churn_num"]].dropna().copy()
    out = tmp.groupby(group_col, dropna=False)["_churn_num"].agg(customers="count", churned="sum", churn_rate="mean").reset_index()
    out["retained"] = out["customers"] - out["churned"]
    out["churn_rate_pct"] = out["churn_rate"] * 100
    return out

def chart_layout(fig, height=360):
    fig.update_layout(
        height=height, paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="DM Sans", color="#344256"),
        margin=dict(l=20, r=20, t=45, b=20),
        legend_title_text="", hoverlabel=dict(bgcolor="white"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#e6ebf1")
    fig.update_yaxes(gridcolor="#edf1f5", zeroline=False)
    return fig

def show_missing_files():
    required = [DATA_FILE, MODEL_FILE, RISK_FILE, X_TRAIN_FILE]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        st.error("Some required project files are missing from the app.py folder:")
        for name in missing:
            st.write(f"• `{name}`")
        st.info("Place the listed files beside app.py, then refresh the website. The model comparison CSV is optional.")
        st.stop()

def get_model_feature_order(model, fallback):
    # Prefer saved training columns; then model's own feature metadata; then known schema.
    if X_TRAIN_FILE.exists():
        cols = list(pd.read_csv(X_TRAIN_FILE, nrows=0).columns)
        if len(cols) == 23:
            return cols
    if hasattr(model, "feature_names_in_"):
        cols = list(model.feature_names_in_)
        if len(cols) == 23:
            return cols
    return fallback

def make_customer_row(values, feature_order):
    row = pd.DataFrame([values])
    # Reindex strictly to the exact model training schema.
    row = row.reindex(columns=feature_order, fill_value=0)
    return row.astype(float)

def get_churn_probability(model, row):
    if not hasattr(model, "predict_proba"):
        raise ValueError("The saved model does not provide predict_proba().")
    probs = model.predict_proba(row)[0]
    classes = list(getattr(model, "classes_", [0, 1]))
    positive_index = classes.index(1) if 1 in classes else (classes.index("Yes") if "Yes" in classes else len(probs)-1)
    return float(probs[positive_index])

def risk_band(prob):
    # Risk bands align with Step 7 risk logic if the project report used these cutoffs.
    if prob < 0.30:
        return "Low"
    if prob < 0.60:
        return "Medium"
    return "High"

def recommendations(customer, risk):
    actions = []
    if customer.get("Contract") == "Month-to-month":
        actions.append("Offer a suitable one-year or two-year contract with a clear loyalty benefit.")
    if customer.get("MonthlyCharges", 0) >= 80:
        actions.append("Review the customer's bill and offer a lower-cost plan or relevant bundle.")
    if customer.get("OnlineSecurity") == "No":
        actions.append("Explain the value of online security and offer an appropriate security package.")
    if customer.get("TechSupport") == "No":
        actions.append("Offer a technical-support option and check whether previous support issues exist.")
    if customer.get("tenure", 0) <= 12:
        actions.append("Provide an onboarding check-in and proactive help during the early customer period.")
    if customer.get("PaymentMethod") == "Electronic check":
        actions.append("Offer convenient automatic payment options and explain available payment choices.")
    if customer.get("InternetService") == "Fiber optic":
        actions.append("Check service quality, speed satisfaction and whether the plan matches usage.")
    if risk == "High":
        actions.insert(0, "Prioritize a personal retention contact and ask about the customer's main concern.")
    elif risk == "Medium":
        actions.insert(0, "Schedule a proactive satisfaction check before the next billing cycle.")
    if not actions:
        actions.append("Maintain regular satisfaction checks and communicate relevant service benefits.")
    return actions

def safe_numeric(series):
    return pd.to_numeric(series, errors="coerce")

def build_retention_opportunities(data):
    """Find high-churn customer segments from the loaded dataset and pair them with actions."""
    work = data.copy()
    overall_rate = float(work["_churn_num"].mean() * 100) if len(work) else 0.0
    opportunities = []

    # Segment definitions and actions are explicit; rates/counts are calculated from the real data.
    segment_specs = [
        ("Contract", "Month-to-month", "Month-to-month contracts",
         "Contact these customers before renewal. Offer a clearly priced 12-month option with a loyalty benefit; explain flexibility and cancellation terms rather than pressuring them."),
        ("PaymentMethod", "Electronic check", "Electronic-check payments",
         "Offer help switching to a convenient automatic payment method. Explain payment dates, reminders and security; do not make a discount the only reason to switch."),
        ("InternetService", "Fiber optic", "Fiber-optic internet customers",
         "Run a service-quality check: speed, outages, installation experience and support history. Resolve reported reliability issues before proposing a plan change."),
        ("OnlineSecurity", "No", "Customers without online security",
         "Ask whether security is a concern and demonstrate the available protection option. Offer it only when it fits the customer's needs and budget."),
        ("TechSupport", "No", "Customers without tech support",
         "Proactively check whether the customer has unresolved technical issues. Provide a support walkthrough and explain available support plans."),
        ("PaperlessBilling", "Yes", "Paperless-billing customers",
         "Check whether bill amount changes are understood. Send a simple bill breakdown and alerts for upcoming or unusual charges."),
    ]
    for column, value, label, action in segment_specs:
        if column not in work.columns:
            continue
        segment = work[work[column].astype(str).str.strip().str.casefold() == value.casefold()]
        if len(segment) < 25:
            continue
        rate = float(segment["_churn_num"].mean() * 100)
        opportunities.append({"Customer segment": label, "Customers": len(segment),
                              "Churned": int(segment["_churn_num"].sum()),
                              "Churn rate": rate, "Above overall": rate-overall_rate,
                              "Practical action": action})

    # Tenure and monthly-charge segments are derived from actual numeric values.
    if "tenure" in work.columns:
        tenure = pd.to_numeric(work["tenure"], errors="coerce")
        segment = work[tenure.le(12)]
        if len(segment) >= 25:
            rate = float(segment["_churn_num"].mean() * 100)
            opportunities.append({"Customer segment":"Tenure: 0–12 months", "Customers":len(segment),
                "Churned":int(segment["_churn_num"].sum()), "Churn rate":rate, "Above overall":rate-overall_rate,
                "Practical action":"Create a first-year care journey: welcome check-in after activation, setup assistance, a 30/60/90-day satisfaction check and fast escalation for unresolved issues."})
    if "MonthlyCharges" in work.columns:
        charges = pd.to_numeric(work["MonthlyCharges"], errors="coerce")
        cutoff = charges.quantile(.75)
        segment = work[charges.ge(cutoff)]
        if len(segment) >= 25:
            rate = float(segment["_churn_num"].mean() * 100)
            opportunities.append({"Customer segment":f"Monthly charges: top 25% (≥ ${cutoff:.2f})", "Customers":len(segment),
                "Churned":int(segment["_churn_num"].sum()), "Churn rate":rate, "Above overall":rate-overall_rate,
                "Practical action":"Review the customer's itemized bill and service usage. Identify unused add-ons, unexpected charges or a better-fitting plan; present a personalized comparison before offering changes."})

    result = pd.DataFrame(opportunities)
    if not result.empty:
        result = result.sort_values(["Churn rate", "Customers"], ascending=[False, False]).reset_index(drop=True)
    return overall_rate, result

# -------------------------- LOAD PROJECT DATA --------------------

show_missing_files()

raw = clean_raw_data(load_csv(str(DATA_FILE)))
risk_df = load_csv(str(RISK_FILE))
x_train = load_csv(str(X_TRAIN_FILE))
model_data = load_model(str(MODEL_FILE))

if isinstance(model_data, dict):
    model = model_data["pipeline"]
    THRESHOLD = float(model_data["threshold"])
    feature_order = model_data["feature_names"]
else:
    model = model_data
    feature_order = get_model_feature_order(model, FEATURES)

if "Churn" not in raw.columns:
    st.error("The original dataset does not contain a 'Churn' column. Please verify the IBM Telco CSV.")
    st.stop()

raw["_churn_num"] = churn_flag(raw["Churn"])
raw = raw.dropna(subset=["_churn_num"]).copy()
raw["_churn_label"] = raw["_churn_num"].map({1: "Churned", 0: "Retained"})

# Derive safe common report columns.
risk_col = find_column(risk_df, ["risklevel", "risk"])
prob_col = find_column(risk_df, ["churnprobability", "probability", "churnprob", "prob"])
pred_col = find_column(risk_df, ["predictedchurn", "prediction", "predicted"])
actual_col = find_column(risk_df, ["actualchurn", "churn", "actual"])
id_col = find_column(risk_df, ["customerid", "customer_id", "id"])

# Sidebar
with st.sidebar:
    st.markdown("## ◈ ChurnIQ")
    st.caption("CUSTOMER INTELLIGENCE PLATFORM")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["Home", "Customer Analysis", "Customer Prediction", "Risk Explorer",
         "Explainability", "Retention Recommendations", "Model Performance", "Project Information"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.caption("IBM Telco Customer Churn")
    st.caption("Classification • Explainable AI • Retention")
    st.caption("Decision threshold: 0.5242")

# ------------------------------- HOME ----------------------------

if page == "Home":
    st.markdown('<div class="section-kicker">Customer intelligence overview</div>', unsafe_allow_html=True)
    st.title("Customer Churn Overview")
    st.write("A company-level view of customer retention, churn patterns and predicted customer risk.")

    total = len(raw)
    churned = int(raw["_churn_num"].sum())
    retained = total - churned
    rate = churned / total * 100 if total else 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total customers", f"{total:,}")
    c2.metric("Churned customers", f"{churned:,}")
    c3.metric("Retained customers", f"{retained:,}")
    c4.metric("Overall churn rate", pct(rate))

    st.markdown("### Customer retention snapshot")
    a, b = st.columns([1.05, 1])
    with a:
        fig = px.pie(pd.DataFrame({"Status":["Retained","Churned"],"Customers":[retained,churned]}),
                     names="Status", values="Customers", hole=.62,
                     color="Status", color_discrete_map={"Retained":"#168f89","Churned":"#d97757"})
        fig.update_traces(textposition="inside", textinfo="label+percent")
        st.plotly_chart(chart_layout(fig, 350), use_container_width=True)
    with b:
        if "Contract" in raw.columns:
            cs = churn_summary(raw, "Contract")
            fig = px.bar(cs, x="Contract", y="churn_rate_pct", text=cs["churn_rate_pct"].map(lambda x:f"{x:.1f}%"),
                         color="Contract", color_discrete_sequence=["#315b86","#168f89","#7b9bb8"])
            fig.update_layout(yaxis_title="Churn rate (%)", xaxis_title="")
            st.plotly_chart(chart_layout(fig, 350), use_container_width=True)
        else:
            st.info("Contract field is unavailable in the dataset.")
    st.markdown("### Risk report summary")
    if risk_col:
        risk_counts = risk_df[risk_col].astype(str).str.title().value_counts().reindex(["Low","Medium","High"]).fillna(0).astype(int)
        r1, r2, r3 = st.columns(3)
        r1.metric("Low risk", f"{risk_counts.get('Low',0):,}")
        r2.metric("Medium risk", f"{risk_counts.get('Medium',0):,}")
        r3.metric("High risk", f"{risk_counts.get('High',0):,}")
        fig = px.bar(x=risk_counts.index, y=risk_counts.values, text=risk_counts.values,
                     color=risk_counts.index, color_discrete_map={"Low":"#168f89","Medium":"#e0a43b","High":"#d97757"})
        fig.update_layout(xaxis_title="Risk level", yaxis_title="Customers", showlegend=False)
        st.plotly_chart(chart_layout(fig, 300), use_container_width=True)
    else:
        st.warning("Risk level column was not detected in churn_risk_report.csv.")
    st.caption("All company-level counts and churn rates above are calculated from the original IBM Telco dataset. Risk counts come from the Step 7 risk report.")

# ------------------------- CUSTOMER ANALYSIS ---------------------

elif page == "Customer Analysis":
    st.markdown('<div class="section-kicker">Exploratory data analysis</div>', unsafe_allow_html=True)
    st.title("Customer Analysis")
    st.write("Explore customer behaviour and compare observed churn rates across demographic, service, billing and contract attributes.")
    st.info("These are descriptive relationships in the dataset. They show association, not proof that a feature causes churn.")

    total = len(raw)
    churned = int(raw["_churn_num"].sum())
    c1,c2,c3 = st.columns(3)
    c1.metric("Customers analysed", f"{total:,}")
    c2.metric("Customers churned", f"{churned:,}")
    c3.metric("Dataset churn rate", pct(churned/total*100 if total else 0))

    categorical_groups = [
        ("Contract", "Contract type"),
        ("PaymentMethod", "Payment method"),
        ("InternetService", "Internet service"),
        ("gender", "Gender"),
        ("SeniorCitizen", "Senior citizen"),
        ("Partner", "Partner status"),
        ("Dependents", "Dependents"),
        ("PaperlessBilling", "Paperless billing"),
        ("OnlineSecurity", "Online security"),
        ("TechSupport", "Technical support"),
        ("PhoneService", "Phone service"),
        ("MultipleLines", "Multiple lines"),
        ("OnlineBackup", "Online backup"),
        ("DeviceProtection", "Device protection"),
        ("StreamingTV", "Streaming TV"),
        ("StreamingMovies", "Streaming movies"),
    ]
    available = [(c, label) for c,label in categorical_groups if c in raw.columns]
    tab_names = ["Key drivers", "Customer profile", "Services & billing", "Detailed data"]
    tabs = st.tabs(tab_names)

    with tabs[0]:
        st.markdown("#### Churn rate by key business dimensions")
        primary = [("Contract","Contract type"),("PaymentMethod","Payment method"),("InternetService","Internet service")]
        cols = st.columns(2)
        idx = 0
        for col, label in primary:
            if col in raw.columns:
                summary = churn_summary(raw, col).sort_values("churn_rate_pct", ascending=False)
                fig = px.bar(summary, x=col, y="churn_rate_pct", text=summary["churn_rate_pct"].map(lambda x:f"{x:.1f}%"),
                             color="churn_rate_pct", color_continuous_scale=["#b9d9d6","#168f89"])
                fig.update_layout(title=f"Churn rate by {label.lower()}", xaxis_title="", yaxis_title="Churn rate (%)", coloraxis_showscale=False)
                cols[idx%2].plotly_chart(chart_layout(fig, 340), use_container_width=True)
                idx += 1
        if "tenure" in raw.columns:
            tenure = raw[["tenure","_churn_num"]].copy()
            tenure["Tenure group"] = pd.cut(tenure["tenure"], bins=[-1,6,12,24,48,60,72], labels=["0–6","7–12","13–24","25–48","49–60","61–72"])
            summary = churn_summary(tenure, "Tenure group")
            fig = px.bar(summary, x="Tenure group", y="churn_rate_pct", text=summary["churn_rate_pct"].map(lambda x:f"{x:.1f}%"), color_discrete_sequence=["#315b86"])
            fig.update_layout(title="Churn rate by customer tenure", xaxis_title="Tenure (months)", yaxis_title="Churn rate (%)")
            st.plotly_chart(chart_layout(fig, 340), use_container_width=True)
        if "MonthlyCharges" in raw.columns:
            d = raw[["MonthlyCharges","_churn_label"]].copy()
            fig = px.histogram(d, x="MonthlyCharges", color="_churn_label", nbins=35, barmode="overlay", opacity=.72,
                               color_discrete_map={"Churned":"#d97757","Retained":"#168f89"})
            fig.update_layout(title="Monthly charges distribution by churn status", xaxis_title="Monthly charges ($)", yaxis_title="Customers")
            st.plotly_chart(chart_layout(fig, 350), use_container_width=True)

    with tabs[1]:
        st.markdown("#### Demographic and household profile")
        demographic = [("gender","Gender"),("SeniorCitizen","Senior citizen"),("Partner","Partner"),("Dependents","Dependents")]
        for i in range(0,len(demographic),2):
            cA,cB = st.columns(2)
            for j,(col,label) in enumerate(demographic[i:i+2]):
                if col in raw.columns:
                    sm = churn_summary(raw,col)
                    fig = px.bar(sm,x=col,y="churn_rate_pct",text=sm["churn_rate_pct"].map(lambda x:f"{x:.1f}%"),color_discrete_sequence=["#315b86"])
                    fig.update_layout(title=f"Churn rate by {label.lower()}",xaxis_title="",yaxis_title="Churn rate (%)")
                    (cA if j==0 else cB).plotly_chart(chart_layout(fig,320),use_container_width=True)
        st.write("**Interpretation:** Compare the churn rates across groups. Differences may help the company decide where to investigate customer experience further.")

    with tabs[2]:
        st.markdown("#### Service adoption and billing behaviour")
        service_cols = ["PhoneService","MultipleLines","InternetService","OnlineSecurity","OnlineBackup",
                        "DeviceProtection","TechSupport","StreamingTV","StreamingMovies","PaperlessBilling","PaymentMethod"]
        chosen = [c for c in service_cols if c in raw.columns]
        if chosen:
            selected = st.selectbox("Choose a service or billing attribute", chosen)
            sm = churn_summary(raw,selected).sort_values("churn_rate_pct",ascending=False)
            fig = px.bar(sm,x=selected,y="churn_rate_pct",text=sm["churn_rate_pct"].map(lambda x:f"{x:.1f}%"),
                         color="churn_rate_pct",color_continuous_scale=["#b9d9d6","#168f89"])
            fig.update_layout(title=f"Observed churn rate by {selected}",xaxis_title="",yaxis_title="Churn rate (%)",coloraxis_showscale=False)
            st.plotly_chart(chart_layout(fig,380),use_container_width=True)
            st.dataframe(sm[[selected,"customers","churned","retained","churn_rate_pct"]].rename(columns={
                "customers":"Customers","churned":"Churned","retained":"Retained","churn_rate_pct":"Churn rate (%)"
            }).style.format({"Churn rate (%)":"{:.2f}%"}),use_container_width=True,hide_index=True)
        else:
            st.warning("No service columns were detected.")

    with tabs[3]:
        st.markdown("#### Detailed churn-rate table")
        selected_dim = st.selectbox("Select a dimension", [c for c,_ in available], key="detail_dim")
        sm = churn_summary(raw,selected_dim).sort_values("churn_rate_pct",ascending=False)
        st.dataframe(sm.rename(columns={selected_dim:"Category","customers":"Customers","churned":"Churned","retained":"Retained","churn_rate_pct":"Churn rate (%)"})[
            ["Category","Customers","Churned","Retained","Churn rate (%)"]
        ].style.format({"Churn rate (%)":"{:.2f}%"}),use_container_width=True,hide_index=True)
        st.download_button("Download analysis table",sm.to_csv(index=False).encode("utf-8"),file_name=f"churn_analysis_{selected_dim}.csv",mime="text/csv")

    st.markdown("### Key findings from the project analysis")
    findings = [
        ("Month-to-month contracts","42.71% churn","Higher observed churn than one-year and two-year contracts."),
        ("One-year contracts","11.27% churn","Lower observed churn than month-to-month contracts."),
        ("Two-year contracts","2.83% churn","Lowest observed churn among the three contract types."),
        ("Electronic check","45.29% churn","Highest churn rate among the payment methods in the completed EDA."),
        ("Fiber optic internet","41.89% churn","Higher observed churn than other internet service groups."),
    ]
    for name,value,desc in findings:
        st.markdown(f"**{name} — {value}.** {desc}")
    st.caption("The listed percentages are the previously calculated project EDA findings. Charts and tables above recalculate from the source CSV.")

# ----------------------- CUSTOMER PREDICTION ---------------------

elif page == "Customer Prediction":
    st.markdown('<div class="section-kicker">Individual customer assessment</div>', unsafe_allow_html=True)
    st.title("Customer Churn Prediction")
    st.write("Enter a customer's service and billing details. The saved optimized Logistic Regression model estimates churn probability.")
    st.warning("The prediction is a model estimate, not a guarantee that a customer will leave.")
    with st.form("customer_prediction_form"):
        st.markdown("#### Customer profile")
        c1,c2,c3 = st.columns(3)
        gender = c1.selectbox("Gender",["Female","Male"])
        senior = c2.selectbox("Senior citizen",["No","Yes"])
        partner = c3.selectbox("Has partner",["No","Yes"])
        dependents = c1.selectbox("Has dependents",["No","Yes"])
        tenure = c2.slider("Tenure (months)",0,72,12)
        phone = c3.selectbox("Phone service",["Yes","No"])
        st.markdown("#### Services")
        c1,c2,c3 = st.columns(3)
        internet = c1.selectbox("Internet service",["DSL","Fiber optic","No"])
        multiple = c2.selectbox("Multiple lines",["No","Yes","No phone service"])
        security = c3.selectbox("Online security",["No","Yes","No internet service"])
        backup = c1.selectbox("Online backup",["No","Yes","No internet service"])
        protection = c2.selectbox("Device protection",["No","Yes","No internet service"])
        support = c3.selectbox("Tech support",["No","Yes","No internet service"])
        streaming_tv = c1.selectbox("Streaming TV",["No","Yes","No internet service"])
        streaming_movies = c2.selectbox("Streaming movies",["No","Yes","No internet service"])
        paperless = c3.selectbox("Paperless billing",["Yes","No"])
        st.markdown("#### Contract and billing")
        c1,c2,c3 = st.columns(3)
        contract = c1.selectbox("Contract",["Month-to-month","One year","Two year"])
        payment = c2.selectbox("Payment method",["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"])
        monthly = c3.number_input("Monthly charges ($)",min_value=0.0,max_value=300.0,value=70.0,step=1.0)
        total_charges = st.number_input("Total charges ($)",min_value=0.0,max_value=20000.0,value=float(monthly*tenure),step=10.0)
        submitted = st.form_submit_button("Predict customer churn",type="primary",use_container_width=True)

    if submitted:
        def yn(v): return 1 if v=="Yes" else 0
        values = {
            "gender":1 if gender=="Male" else 0,
            "SeniorCitizen":yn(senior),"Partner":yn(partner),"Dependents":yn(dependents),
            "tenure":tenure,"PhoneService":yn(phone),
            "MultipleLines":yn(multiple),"OnlineSecurity":yn(security),"OnlineBackup":yn(backup),
            "DeviceProtection":yn(protection),"TechSupport":yn(support),"StreamingTV":yn(streaming_tv),
            "StreamingMovies":yn(streaming_movies),"PaperlessBilling":yn(paperless),
            "MonthlyCharges":monthly,"TotalCharges":total_charges,
            "InternetService_Fiber optic":1 if internet=="Fiber optic" else 0,
            "InternetService_No":1 if internet=="No" else 0,
            "Contract_One year":1 if contract=="One year" else 0,
            "Contract_Two year":1 if contract=="Two year" else 0,
            "PaymentMethod_Credit card (automatic)":1 if payment=="Credit card (automatic)" else 0,
            "PaymentMethod_Electronic check":1 if payment=="Electronic check" else 0,
            "PaymentMethod_Mailed check":1 if payment=="Mailed check" else 0,
        }
        try:
            row = make_customer_row(values,feature_order)
            probability = get_churn_probability(model,row)
            prediction = "Churn" if probability >= THRESHOLD else "No Churn"
            band = risk_band(probability)
            st.markdown("---")
            st.markdown("### Prediction result")
            a,b,c = st.columns(3)
            a.metric("Churn probability",pct(probability*100))
            b.metric("Predicted outcome",prediction)
            c.metric("Risk category",band)
            gauge = go.Figure(go.Indicator(mode="gauge+number",value=probability*100,number={"suffix":"%"},
                title={"text":"Estimated churn probability"},
                gauge={"axis":{"range":[0,100]},"bar":{"color":"#315b86"},"steps":[
                    {"range":[0,30],"color":"#d9eee9"},{"range":[30,60],"color":"#fff0d1"},{"range":[60,100],"color":"#f7dfd9"}],
                    "threshold":{"line":{"color":"#14263f","width":3},"thickness":.75,"value":THRESHOLD*100}}))
            st.plotly_chart(chart_layout(gauge,300),use_container_width=True)
            if prediction=="Churn":
                st.error(f"The model predicts **Churn** because probability is at or above the {THRESHOLD:.4f} decision threshold.")
            else:
                st.success(f"The model predicts **No Churn** because probability is below the {THRESHOLD:.4f} decision threshold.")
            cust = {"Contract":contract,"MonthlyCharges":monthly,"OnlineSecurity":security,"TechSupport":support,
                    "tenure":tenure,"PaymentMethod":payment,"InternetService":internet}
            st.markdown("### Suggested retention actions")
            for action in recommendations(cust,band):
                st.markdown(f"- {action}")
            st.session_state["last_prediction"] = {"probability":probability,"risk":band,"prediction":prediction,"values":values,"customer":cust}
        except Exception as e:
            st.error(f"Prediction could not be completed: {e}")
            st.info("Please check that the saved model was trained with the 23-feature preprocessing schema described in this project.")

# --------------------------- RISK EXPLORER -----------------------

elif page == "Risk Explorer":
    st.markdown('<div class="section-kicker">Portfolio risk monitoring</div>', unsafe_allow_html=True)
    st.title("Customer Risk Explorer")
    st.write("Explore the 1,409 test customers scored by the completed Step 7 pipeline.")
    if not risk_col:
        st.error("Could not detect the risk-level column in churn_risk_report.csv.")
        st.write("Available columns:", list(risk_df.columns))
        st.stop()
    risk_df = risk_df.copy()
    risk_df["_risk_clean"] = risk_df[risk_col].astype(str).str.title()
    counts = risk_df["_risk_clean"].value_counts()
    a,b,c = st.columns(3)
    a.metric("Low risk",f"{counts.get('Low',0):,}")
    b.metric("Medium risk",f"{counts.get('Medium',0):,}")
    c.metric("High risk",f"{counts.get('High',0):,}")
    if prob_col:
        prob_values = pd.to_numeric(risk_df[prob_col],errors="coerce")
        # Report probabilities may be stored either as 0-1 or 0-100.
        if prob_values.max(skipna=True) <= 1.0:
            risk_df["_prob_pct"] = prob_values*100
        else:
            risk_df["_prob_pct"] = prob_values
    else:
        risk_df["_prob_pct"] = np.nan
    fig = px.histogram(risk_df,x="_prob_pct",color="_risk_clean",nbins=25,
                       color_discrete_map={"Low":"#168f89","Medium":"#e0a43b","High":"#d97757"})
    fig.update_layout(title="Distribution of customer churn probabilities",xaxis_title="Churn probability (%)",yaxis_title="Customers")
    st.plotly_chart(chart_layout(fig,330),use_container_width=True)
    f1,f2,f3 = st.columns([1,1,1.4])
    chosen_risk = f1.multiselect("Risk level",["Low","Medium","High"],default=["Low","Medium","High"])
    min_prob = f2.slider("Minimum churn probability (%)",0,100,0)
    search_text = f3.text_input("Search customer ID")
    filtered = risk_df[risk_df["_risk_clean"].isin(chosen_risk)].copy()
    if prob_col:
        filtered = filtered[filtered["_prob_pct"].fillna(-1)>=min_prob]
    if id_col and search_text:
        filtered = filtered[filtered[id_col].astype(str).str.contains(search_text,case=False,na=False)]
    st.markdown(f"**Showing {len(filtered):,} of {len(risk_df):,} customers**")
    display_cols = [c for c in [id_col,risk_col,prob_col,pred_col,actual_col] if c and c in filtered.columns]
    if not display_cols:
        display_cols = list(filtered.columns[:8])
    st.dataframe(filtered[display_cols],use_container_width=True,hide_index=True)
    st.download_button("Download filtered risk report",filtered.drop(columns=["_risk_clean","_prob_pct"],errors="ignore").to_csv(index=False).encode("utf-8"),
                       file_name="filtered_customer_risk_report.csv",mime="text/csv")
    st.caption("Risk categories and customer-level predictions are read from the Step 7 output. They are not recalculated in this page.")

# --------------------------- EXPLAINABILITY ----------------------

elif page == "Explainability":
    st.markdown('<div class="section-kicker">Explainable artificial intelligence</div>', unsafe_allow_html=True)
    st.title("Model Explainability")
    st.write("Understand which input features are influential in the saved Logistic Regression model.")
    st.info("SHAP values explain the model's output relative to a background dataset. They do not prove causation.")
    try:
        import shap
        explainer = shap.LinearExplainer(model, x_train, feature_perturbation="interventional")
        shap_values = explainer(x_train.sample(min(500,len(x_train)),random_state=42))
        mean_abs = np.abs(np.asarray(shap_values.values)).mean(axis=0)
        importance = pd.DataFrame({"Feature":list(x_train.columns),"Mean absolute SHAP value":mean_abs}).sort_values("Mean absolute SHAP value",ascending=False).head(15)
        fig = px.bar(importance.sort_values("Mean absolute SHAP value"),x="Mean absolute SHAP value",y="Feature",orientation="h",
                     color="Mean absolute SHAP value",color_continuous_scale=["#b9d9d6","#168f89"])
        fig.update_layout(title="Global feature importance (mean |SHAP value|)",coloraxis_showscale=False)
        st.plotly_chart(chart_layout(fig,500),use_container_width=True)
        st.dataframe(importance,use_container_width=True,hide_index=True)
    except Exception as e:
        st.warning(f"SHAP explanation could not be generated in this environment: {e}")
        st.write("Project-level influential features identified in the completed Step 7 analysis:")
        drivers = ["tenure","MonthlyCharges","InternetService_Fiber optic","Contract_Two year",
                   "PaymentMethod_Electronic check","PaperlessBilling","OnlineSecurity","TechSupport"]
        for i,d in enumerate(drivers,1):
            st.write(f"{i}. {d}")
    st.markdown("### How to interpret the explanation")
    st.write("- A larger absolute SHAP value means a feature has a stronger influence on the model output for the evaluated data.")
    st.write("- Positive and negative SHAP directions depend on the model output convention and the selected class.")
    st.write("- Global importance summarises influence across many customers; an individual customer's explanation can differ.")

# --------------------- RETENTION RECOMMENDATIONS -----------------

elif page == "Retention Recommendations":
    st.markdown('<div class="section-kicker">Evidence-led customer retention</div>', unsafe_allow_html=True)
    st.title("Retention Recommendations")
    st.write("Practical retention actions generated from the churn patterns in the IBM Telco customer dataset.")
    overall_rate, opportunities = build_retention_opportunities(raw)

    m1, m2, m3 = st.columns(3)
    m1.metric("Overall churn rate", pct(overall_rate))
    m2.metric("Segments assessed", f"{len(opportunities):,}")
    if not opportunities.empty:
        top = opportunities.iloc[0]
        m3.metric("Highest observed segment churn", pct(top["Churn rate"]))
    else:
        m3.metric("Highest observed segment churn", "N/A")

    st.info("The segment sizes and churn rates below are calculated live from the loaded dataset. Actions are practical suggestions based on each observed pattern; they are not proven causal effects or guaranteed outcomes.")

    if not opportunities.empty:
        st.markdown("### Where should the company focus first?")
        display = opportunities[["Customer segment", "Customers", "Churned", "Churn rate", "Above overall"]].copy()
        display["Churn rate"] = display["Churn rate"].map(lambda x: f"{x:.2f}%")
        display["Above overall"] = display["Above overall"].map(lambda x: f"{x:+.2f} percentage points")
        st.dataframe(display, use_container_width=True, hide_index=True)

        chart_data = opportunities.sort_values("Churn rate", ascending=True)
        fig = px.bar(chart_data, x="Churn rate", y="Customer segment", orientation="h",
                     text=chart_data["Churn rate"].map(lambda x: f"{x:.1f}%"),
                     color="Churn rate", color_continuous_scale=["#b9d9d6", "#168f89"])
        fig.add_vline(x=overall_rate, line_dash="dash", line_color="#d97757",
                      annotation_text=f"Overall: {overall_rate:.1f}%")
        fig.update_layout(title="Observed churn rate by customer segment", xaxis_title="Churn rate (%)",
                          yaxis_title="", coloraxis_showscale=False)
        st.plotly_chart(chart_layout(fig, max(350, 48*len(chart_data))), use_container_width=True)

        st.markdown("### Recommended actions for each segment")
        st.caption("Prioritize segments with a higher churn rate and a meaningful number of customers. The table above provides the evidence; the actions below translate it into operational steps.")
        for _, item in opportunities.iterrows():
            delta = item["Above overall"]
            status = f"{delta:+.1f} percentage points vs overall"
            with st.container(border=True):
                left, right = st.columns([1.1, 2.4])
                with left:
                    st.markdown(f"**{item['Customer segment']}**")
                    st.metric("Segment churn rate", pct(item["Churn rate"]))
                    st.caption(f"{int(item['Customers']):,} customers · {int(item['Churned']):,} churned")
                    st.caption(status)
                with right:
                    st.markdown("**Practical retention action**")
                    st.write(item["Practical action"])

        csv = opportunities.to_csv(index=False).encode("utf-8")
        st.download_button("Download retention action plan (CSV)", data=csv,
                           file_name="data_driven_retention_action_plan.csv", mime="text/csv")
    else:
        st.warning("The required customer attributes were not found, so no segment action plan could be calculated.")

    if "last_prediction" in st.session_state:
        st.divider()
        st.markdown("### Actions for the most recently analysed customer")
        last = st.session_state["last_prediction"]
        a,b,c = st.columns(3)
        a.metric("Churn probability",pct(last["probability"]*100))
        b.metric("Prediction",last["prediction"])
        c.metric("Risk",last["risk"])
        for action in recommendations(last["customer"],last["risk"]):
            st.markdown(f"- {action}")
    else:
        st.caption("Run a customer assessment in the Customer Prediction page to see recommendations tailored to that individual customer here.")

# ------------------------- MODEL PERFORMANCE --------------------

elif page == "Model Performance":
    st.markdown('<div class="section-kicker">Machine learning evaluation</div>', unsafe_allow_html=True)
    st.title("Model Performance")
    st.write("Review the initial model comparison and the separate optimization results recorded in the project.")
    if COMPARISON_FILE.exists():
        comp = load_csv(str(COMPARISON_FILE))
        st.markdown("### Classification model comparison")
        st.dataframe(comp,use_container_width=True,hide_index=True)
        model_col = find_column(comp,["model","classifier","algorithm"])
        metric_candidates = ["Accuracy","Precision","Recall","F1-score","F1 Score","ROC-AUC","ROC AUC"]
        available_metrics = [c for c in comp.columns if any(m.lower().replace("-","").replace(" ","") in str(c).lower().replace("-","").replace(" ","") for m in metric_candidates)]
        if model_col and available_metrics:
            chosen_metric = st.selectbox("Compare models using",available_metrics)
            chart_df = comp[[model_col,chosen_metric]].copy()
            chart_df[chosen_metric] = pd.to_numeric(chart_df[chosen_metric],errors="coerce")
            fig = px.bar(chart_df,x=model_col,y=chosen_metric,text=chosen_metric,color=chosen_metric,color_continuous_scale=["#b9d9d6","#168f89"])
            fig.update_layout(title=f"Model comparison: {chosen_metric}",xaxis_title="",yaxis_title=chosen_metric,coloraxis_showscale=False)
            st.plotly_chart(chart_layout(fig,360),use_container_width=True)
    else:
        st.warning("model_comparison_results.csv is not present. The verified initial results are shown below.")
        comp = pd.DataFrame([
            ["Logistic Regression",80.55,65.82,55.61,60.29,84.22],
            ["Decision Tree",79.56,63.35,54.55,58.62,82.68],
            ["Random Forest",80.06,66.43,50.27,57.23,84.05],
            ["KNN",77.71,58.38,55.88,57.10,81.45],
            ["SVM",79.49,65.34,48.40,55.61,79.82],
        ],columns=["Model","Accuracy (%)","Precision (%)","Recall (%)","F1-score (%)","ROC-AUC (%)"])
        st.dataframe(comp,use_container_width=True,hide_index=True)
    st.markdown("### Optimization results")
    a,b,c = st.columns(3)
    a.metric("Selected strategy","Class weights")
    b.metric("Best CV F1-score","0.6329")
    c.metric("Decision threshold","0.5242")
    st.write("Out-of-fold precision: **0.547** · Recall: **0.763** · F1-score: **0.637**")
    st.warning("The initial test-set metrics and optimized out-of-fold metrics are different evaluation procedures. Compare them with that distinction in mind.")
    st.markdown("### Metric definitions")
    definitions = [
        ("Accuracy","Fraction of all predictions that are correct."),
        ("Precision","Among customers predicted to churn, the fraction who actually churned."),
        ("Recall","Among customers who actually churned, the fraction detected by the model."),
        ("F1-score","Harmonic mean of precision and recall."),
        ("ROC-AUC","How well the model ranks churners above non-churners across thresholds."),
    ]
    for name,desc in definitions:
        st.markdown(f"**{name}:** {desc}")

# ------------------------- PROJECT INFORMATION -------------------

elif page == "Project Information":
    st.markdown('<div class="section-kicker">Project documentation</div>', unsafe_allow_html=True)
    st.title("Project Information")
    st.write("Customer Churn Prediction Using Classification Models")
    st.markdown("### 1. Problem statement")
    st.write("Telecom companies lose revenue when customers discontinue services. This project uses historical customer and service information to estimate churn risk and support retention planning.")
    st.markdown("### 2. Objectives")
    for item in ["Analyse historical customer churn patterns.","Train and compare classification algorithms.","Improve the selected classifier using class weighting, hyperparameter tuning and threshold selection.","Estimate customer-level churn probability.","Segment customers into risk groups.","Explain influential model features using SHAP.","Suggest practical retention actions."]:
        st.markdown(f"- {item}")
    st.markdown("### 3. Dataset")
    st.write(f"Source: IBM Telco Customer Churn sample dataset. Records available after cleaning: **{len(raw):,}**. Target: **Churn** (Yes/No).")
    st.markdown("### 4. Project workflow")
    workflow = ["Raw dataset","Data preprocessing","Exploratory data analysis","Train five classification models","Evaluate and compare models","Optimize Logistic Regression","Generate churn risk report and SHAP explanations","Streamlit customer intelligence application"]
    for i,step in enumerate(workflow,1):
        st.markdown(f"**Step {i}.** {step}")
    st.markdown("### 5. Algorithms")
    st.write("Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors and Support Vector Machine.")
    st.markdown("### 6. Technologies")
    st.write("Python, Pandas, NumPy, Scikit-learn, Imbalanced-learn, SHAP, Joblib, Plotly and Streamlit.")
    st.markdown("### 7. Limitations")
    st.write("Predictions depend on the quality and representativeness of the sample dataset. Observed relationships are not causal. Retention recommendations are rule-based and have not been validated through a controlled business experiment.")
    st.markdown("### 8. Future enhancements")
    st.write("Integrate live CRM data, monitor model drift, add customer feedback, test retention campaigns and deploy with authentication and role-based access.")

# ------------------------------ FOOTER ---------------------------

st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#8793a3;font-size:.82rem;">'
    'ChurnIQ · Customer Churn Prediction Using Classification Models · Academic project'
    '</div>',
    unsafe_allow_html=True,
)
