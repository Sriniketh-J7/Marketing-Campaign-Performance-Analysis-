"""
app.py
Marketing Campaign Intelligence Platform
Main Streamlit application.

Sections:
  1. Upload & Preview
  2. Data Cleaning
  3. Exploratory Data Analysis
  4. Model Training & Comparison
  5. Feature Importance
  6. Business Insights
  7. Predictions & Downloads
  8. Power BI Integration Guide
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io

from ml_model import (
    clean_data, prepare_features, train_models, evaluate_models,
    get_confusion_matrix, get_classification_report, get_roc_data,
    get_feature_importance, generate_predictions, generate_business_insights
)
from report_generator import generate_pdf_report


# ─────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Marketing Campaign Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .main { background-color: #F5F6FA; }

    /* Metric cards */
    .metric-card {
        background: white;
        border-left: 4px solid #2E75B6;
        padding: 16px 20px;
        border-radius: 6px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.08);
        margin-bottom: 12px;
    }
    .metric-card h3 { color: #1E3A5F; font-size: 13px; margin: 0 0 4px 0; font-weight: 600; }
    .metric-card p  { color: #2E75B6; font-size: 26px; font-weight: 700; margin: 0; }
    .metric-card small { color: #7F8C8D; font-size: 11px; }

    /* Insight card */
    .insight-card {
        background: white;
        border: 1px solid #D6E4F0;
        border-top: 4px solid #2E75B6;
        padding: 16px;
        border-radius: 6px;
        margin-bottom: 12px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    .insight-card h4 { color: #1E3A5F; font-size: 13px; margin: 0 0 6px 0; }
    .insight-card .val { color: #2E75B6; font-size: 22px; font-weight: 700; }
    .insight-card small { color: #7F8C8D; font-size: 11px; display: block; margin-top: 6px; }

    /* Section headers */
    .section-header {
        background: linear-gradient(135deg, #1E3A5F 0%, #2E75B6 100%);
        color: white;
        padding: 12px 20px;
        border-radius: 6px;
        margin: 20px 0 12px 0;
        font-size: 16px;
        font-weight: 600;
    }

    /* Sidebar */
    .css-1d391kg { background-color: #1E3A5F; }

    /* Best model highlight */
    .best-model-badge {
        background: #27AE60;
        color: white;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: 600;
    }

    /* Power BI steps */
    .pbi-step {
        background: #F0F7FF;
        border-left: 3px solid #2E75B6;
        padding: 12px 16px;
        margin-bottom: 8px;
        border-radius: 0 6px 6px 0;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='background:linear-gradient(135deg,#1E3A5F,#2E75B6);
                padding:20px;border-radius:8px;margin-bottom:16px;text-align:center;'>
        <h2 style='color:white;margin:0;font-size:16px;'>📊 Marketing Campaign</h2>
        <p style='color:#D6E4F0;margin:4px 0 0 0;font-size:12px;'>Intelligence Platform</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Navigation")
    section = st.radio("Go to", [
        "🏠 Upload & Preview",
        "🧹 Data Cleaning",
        "📈 Exploratory Analysis",
        "🤖 Model Training",
        "🎯 Feature Importance",
        "💡 Business Insights",
        "📥 Predictions & Downloads",
        "🔗 Power BI Integration",
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("""
    <div style='font-size:11px;color:#7F8C8D;'>
    <b>Dataset:</b> Customer Personality Analysis<br>
    <b>Target:</b> Campaign Response (Binary)<br>
    <b>Models:</b> LR · DT · RF
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# SESSION STATE INIT
# ─────────────────────────────────────────────────────────────────
for key in ["raw_df", "clean_df", "cleaning_report", "models", "metrics_df",
            "X_train", "X_test", "y_train", "y_test", "feature_names",
            "scaler", "X_raw_features", "importance_data", "insights",
            "predictions_df", "selected_model"]:
    if key not in st.session_state:
        st.session_state[key] = None


# ─────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────
def section_header(text):
    st.markdown(f"<div class='section-header'>{text}</div>", unsafe_allow_html=True)


def metric_card(title, value, detail=""):
    st.markdown(f"""
    <div class='metric-card'>
        <h3>{title}</h3>
        <p>{value}</p>
        <small>{detail}</small>
    </div>
    """, unsafe_allow_html=True)


def insight_card(title, value, detail):
    st.markdown(f"""
    <div class='insight-card'>
        <h4>{title}</h4>
        <div class='val'>{value}</div>
        <small>{detail}</small>
    </div>
    """, unsafe_allow_html=True)


PLOTLY_TEMPLATE = "plotly_white"
COLOR_SEQ = ["#2E75B6", "#27AE60", "#E74C3C", "#F39C12", "#8E44AD"]


# ─────────────────────────────────────────────────────────────────
# SECTION 1: UPLOAD & PREVIEW
# ─────────────────────────────────────────────────────────────────
if section == "🏠 Upload & Preview":
    st.title("📊 Marketing Campaign Intelligence Platform")
    st.markdown("**Upload the Customer Personality Analysis dataset to begin.**")

    st.info("""
    **Expected Dataset:** [Customer Personality Analysis](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis) from Kaggle.  
    Download `marketing_campaign.csv` or the tab-separated `.txt` version. Both work.  
    The file should contain columns like `Year_Birth`, `Education`, `Income`, `MntWines`, `Response`, etc.
    """)

    uploaded = st.file_uploader(
        "Upload your CSV file", type=["csv", "txt"],
        help="Supports comma or tab-separated files."
    )

    if uploaded:
        try:
            # Try comma first, then tab
            try:
                df = pd.read_csv(uploaded)
            except Exception:
                uploaded.seek(0)
                df = pd.read_csv(uploaded, sep="\t")

            st.session_state["raw_df"] = df
            st.success(f"✅ Loaded successfully — {df.shape[0]:,} rows × {df.shape[1]} columns")

            section_header("📋 Dataset Preview")
            st.dataframe(df.head(50), use_container_width=True, height=300)

            c1, c2, c3, c4 = st.columns(4)
            with c1: metric_card("Total Records", f"{df.shape[0]:,}")
            with c2: metric_card("Total Features", str(df.shape[1]))
            with c3: metric_card("Missing Values", str(df.isnull().sum().sum()))
            with c4:
                resp_rate = f"{df['Response'].mean()*100:.1f}%" if "Response" in df.columns else "N/A"
                metric_card("Response Rate", resp_rate)

            section_header("📊 Column Overview")
            col_info = pd.DataFrame({
                "Column": df.columns,
                "Dtype": df.dtypes.values,
                "Non-Null": df.count().values,
                "Null": df.isnull().sum().values,
                "Unique": df.nunique().values,
            })
            st.dataframe(col_info, use_container_width=True)

        except Exception as e:
            st.error(f"Failed to read file: {e}")

    elif st.session_state["raw_df"] is not None:
        df = st.session_state["raw_df"]
        st.success(f"✅ Dataset already loaded — {df.shape[0]:,} rows × {df.shape[1]} columns")
        st.dataframe(df.head(20), use_container_width=True)
    else:
        st.markdown("""
        ### How This Platform Works
        1. **Upload** your CSV dataset
        2. **Auto-clean** — missing values, outliers, feature engineering
        3. **EDA** — interactive Plotly visualizations
        4. **Train** Logistic Regression, Decision Tree, Random Forest
        5. **Compare** models with Accuracy, F1, ROC-AUC, Cross-Validation
        6. **Feature Importance** — know what drives campaign response
        7. **Download** predictions CSV with probability scores and segments
        8. **Download** PDF report for stakeholder presentations
        9. **Power BI** integration guide with DAX measures
        """)


# ─────────────────────────────────────────────────────────────────
# SECTION 2: DATA CLEANING
# ─────────────────────────────────────────────────────────────────
elif section == "🧹 Data Cleaning":
    st.title("🧹 Data Cleaning")

    if st.session_state["raw_df"] is None:
        st.warning("Upload a dataset first.")
        st.stop()

    df_raw = st.session_state["raw_df"]

    if st.button("▶ Run Data Cleaning Pipeline", type="primary"):
        with st.spinner("Cleaning data..."):
            try:
                clean_df, report = clean_data(df_raw)
                st.session_state["clean_df"] = clean_df
                st.session_state["cleaning_report"] = report
                st.success("✅ Cleaning complete.")
            except Exception as e:
                st.error(f"Cleaning failed: {e}")
                st.stop()

    if st.session_state["clean_df"] is not None:
        report = st.session_state["cleaning_report"]
        clean_df = st.session_state["clean_df"]

        section_header("📋 Cleaning Summary")
        c1, c2, c3, c4 = st.columns(4)
        with c1: metric_card("Original Shape", str(report.get("original_shape", "")))
        with c2: metric_card("Cleaned Shape", str(report.get("cleaned_shape", "")))
        with c3: metric_card("Duplicates Removed", str(report.get("duplicates_removed", 0)))
        with c4: metric_card("Missing Imputed", str(report.get("missing_values_imputed", 0)))

        section_header("📊 Cleaned Data Preview")
        st.dataframe(clean_df.head(50), use_container_width=True, height=300)

        section_header("🔢 Feature Statistics")
        st.dataframe(clean_df.describe().round(2), use_container_width=True)

        # Missing values heatmap (before)
        section_header("📉 Missing Values — Before Cleaning")
        missing = df_raw.isnull().sum()
        missing = missing[missing > 0]
        if len(missing) > 0:
            fig = px.bar(
                x=missing.index, y=missing.values,
                labels={"x": "Column", "y": "Missing Count"},
                color=missing.values, color_continuous_scale="Blues",
                template=PLOTLY_TEMPLATE
            )
            fig.update_layout(showlegend=False, title="Missing Values per Column (Before Cleaning)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("No missing values in raw dataset.")

        st.markdown("**Columns Dropped:** " + (", ".join(report.get("columns_dropped", [])) or "None"))
        st.markdown("""
        **Engineering Steps Applied:**
        - `Age` derived from `Year_Birth`
        - `Total_Spending` = sum of all `Mnt*` columns
        - `Total_Purchases` = sum of all `*Purchases` columns
        - `Total_Campaigns_Accepted` = sum of `AcceptedCmp1–5`
        - `Family_Size` = marital status + children
        - `Customer_Tenure_Days` from `Dt_Customer`
        - `Marital_Status` simplified → Partner / Single
        - `Education` simplified → Undergraduate / Graduate / Postgraduate
        """)


# ─────────────────────────────────────────────────────────────────
# SECTION 3: EDA
# ─────────────────────────────────────────────────────────────────
elif section == "📈 Exploratory Analysis":
    st.title("📈 Exploratory Data Analysis")

    if st.session_state["clean_df"] is None:
        st.warning("Run Data Cleaning first.")
        st.stop()

    df = st.session_state["clean_df"]
    has_response = "Response" in df.columns

    # ── Response distribution
    section_header("🎯 Campaign Response Distribution")
    if has_response:
        resp_counts = df["Response"].value_counts().reset_index()
        resp_counts.columns = ["Response", "Count"]
        resp_counts["Label"] = resp_counts["Response"].map({0: "No Response", 1: "Responded"})
        c1, c2 = st.columns(2)
        with c1:
            fig = px.pie(resp_counts, names="Label", values="Count",
                         color_discrete_sequence=["#2E75B6", "#27AE60"],
                         template=PLOTLY_TEMPLATE, title="Response Rate")
            fig.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.bar(resp_counts, x="Label", y="Count",
                         color="Label", color_discrete_sequence=["#2E75B6", "#27AE60"],
                         template=PLOTLY_TEMPLATE, title="Response Count")
            st.plotly_chart(fig, use_container_width=True)

    # ── Age distribution
    section_header("👤 Demographic Analysis")
    if "Age" in df.columns:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(df, x="Age", nbins=30, color_discrete_sequence=["#2E75B6"],
                               template=PLOTLY_TEMPLATE, title="Age Distribution")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            if has_response:
                fig = px.box(df, x="Response", y="Age",
                             color="Response", color_discrete_sequence=["#2E75B6", "#27AE60"],
                             template=PLOTLY_TEMPLATE, title="Age by Campaign Response",
                             labels={"Response": "Responded (0=No, 1=Yes)"})
                st.plotly_chart(fig, use_container_width=True)

    # ── Income analysis
    section_header("💰 Income Analysis")
    if "Income" in df.columns:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(df, x="Income", nbins=40, color_discrete_sequence=["#2E75B6"],
                               template=PLOTLY_TEMPLATE, title="Income Distribution")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            if has_response and "Total_Spending" in df.columns:
                fig = px.scatter(df, x="Income", y="Total_Spending",
                                 color="Response", opacity=0.6,
                                 color_discrete_sequence=["#7F8C8D", "#27AE60"],
                                 template=PLOTLY_TEMPLATE,
                                 title="Income vs Total Spending by Response",
                                 labels={"Response": "Responded"})
                st.plotly_chart(fig, use_container_width=True)

    # ── Spending by category
    section_header("🛒 Spending by Product Category")
    mnt_cols = [c for c in df.columns if c.startswith("Mnt")]
    if mnt_cols:
        spend_means = df[mnt_cols].mean().reset_index()
        spend_means.columns = ["Category", "Avg Spending"]
        spend_means["Category"] = spend_means["Category"].str.replace("Mnt", "")
        fig = px.bar(spend_means, x="Category", y="Avg Spending",
                     color="Avg Spending", color_continuous_scale="Blues",
                     template=PLOTLY_TEMPLATE, title="Average Spending per Product Category")
        st.plotly_chart(fig, use_container_width=True)

    # ── Campaign acceptance funnel
    section_header("📣 Campaign Acceptance Funnel")
    cmp_cols = [c for c in df.columns if c.startswith("AcceptedCmp")]
    if cmp_cols:
        cmp_rates = df[cmp_cols].mean() * 100
        fig = go.Figure(go.Funnel(
            y=cmp_cols,
            x=cmp_rates.values,
            textinfo="value+percent initial",
            marker_color=COLOR_SEQ[:len(cmp_cols)]
        ))
        fig.update_layout(title="Campaign Acceptance Rate (%)", template=PLOTLY_TEMPLATE)
        st.plotly_chart(fig, use_container_width=True)

    # ── Correlation heatmap
    section_header("🔥 Correlation Heatmap")
    num_cols = df.select_dtypes(include=np.number).columns[:20]  # Top 20 cols
    corr = df[num_cols].corr()
    fig = go.Figure(data=go.Heatmap(
        z=corr.values.round(2),
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale="RdBu", zmid=0,
        text=corr.values.round(2),
        texttemplate="%{text}",
        textfont={"size": 7},
    ))
    fig.update_layout(title="Feature Correlation Matrix", template=PLOTLY_TEMPLATE,
                      height=600, xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)

    # ── Purchase channels
    section_header("🏪 Purchase Channel Analysis")
    purchase_cols = [c for c in df.columns if "Purchases" in c]
    if purchase_cols:
        pur_means = df[purchase_cols].mean().reset_index()
        pur_means.columns = ["Channel", "Avg Purchases"]
        fig = px.bar(pur_means, x="Channel", y="Avg Purchases",
                     color="Avg Purchases", color_continuous_scale="Blues",
                     template=PLOTLY_TEMPLATE, title="Average Purchases by Channel")
        st.plotly_chart(fig, use_container_width=True)

    # ── Recency
    section_header("⏱ Recency Distribution")
    if "Recency" in df.columns:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(df, x="Recency", nbins=30, color_discrete_sequence=["#2E75B6"],
                               template=PLOTLY_TEMPLATE, title="Days Since Last Purchase")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            if has_response:
                fig = px.violin(df, x="Response", y="Recency",
                                color="Response", box=True,
                                color_discrete_sequence=["#2E75B6", "#27AE60"],
                                template=PLOTLY_TEMPLATE,
                                title="Recency by Response")
                st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────
# SECTION 4: MODEL TRAINING
# ─────────────────────────────────────────────────────────────────
elif section == "🤖 Model Training":
    st.title("🤖 Model Training & Comparison")

    if st.session_state["clean_df"] is None:
        st.warning("Run Data Cleaning first.")
        st.stop()

    df = st.session_state["clean_df"]

    if st.button("▶ Train All Models", type="primary"):
        with st.spinner("Training Logistic Regression, Decision Tree, and Random Forest..."):
            try:
                X_train, X_test, y_train, y_test, feature_names, scaler, X_train_raw, X_test_raw = \
                    prepare_features(df, "Response")
                models = train_models(X_train, y_train)
                metrics_df = evaluate_models(models, X_train, X_test, y_train, y_test)
                importance_data = get_feature_importance(models, feature_names)

                st.session_state.update({
                    "models": models, "metrics_df": metrics_df,
                    "X_train": X_train, "X_test": X_test,
                    "y_train": y_train, "y_test": y_test,
                    "feature_names": feature_names, "scaler": scaler,
                    "X_raw_features": X_train_raw,
                    "importance_data": importance_data,
                    "selected_model": list(models.keys())[0]
                })
                st.success("✅ All models trained successfully.")
            except Exception as e:
                st.error(f"Training failed: {e}")
                st.stop()

    if st.session_state["metrics_df"] is not None:
        metrics_df = st.session_state["metrics_df"]
        models = st.session_state["models"]
        best_model_name = metrics_df.iloc[0]["Model"]

        section_header("🏆 Model Comparison Table")
        st.markdown(f"<span class='best-model-badge'>🥇 Best: {best_model_name}</span>",
                    unsafe_allow_html=True)
        st.dataframe(
            metrics_df.style.highlight_max(
                subset=["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC", "CV F1 Mean"],
                color="#D5F5E3"
            ),
            use_container_width=True, hide_index=True
        )

        # ── Bar chart comparison
        section_header("📊 Metric Comparison Chart")
        metric_cols = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
        fig = go.Figure()
        for i, model in enumerate(metrics_df["Model"]):
            fig.add_trace(go.Bar(
                name=model,
                x=metric_cols,
                y=[metrics_df.iloc[i][m] for m in metric_cols],
                marker_color=COLOR_SEQ[i]
            ))
        fig.update_layout(
            barmode="group", template=PLOTLY_TEMPLATE,
            title="Model Performance Comparison",
            yaxis=dict(range=[0, 1.05])
        )
        st.plotly_chart(fig, use_container_width=True)

        # ── ROC Curves
        section_header("📉 ROC Curves")
        roc_data = get_roc_data(models, st.session_state["X_test"], st.session_state["y_test"])
        fig = go.Figure()
        for i, (name, data) in enumerate(roc_data.items()):
            fig.add_trace(go.Scatter(
                x=data["fpr"], y=data["tpr"],
                mode="lines", name=f"{name} (AUC={data['auc']})",
                line=dict(color=COLOR_SEQ[i], width=2)
            ))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                  line=dict(dash="dash", color="gray"), name="Random"))
        fig.update_layout(
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            title="ROC Curves — All Models",
            template=PLOTLY_TEMPLATE
        )
        st.plotly_chart(fig, use_container_width=True)

        # ── Confusion Matrix
        section_header("🔢 Confusion Matrix")
        selected = st.selectbox("Select Model", list(models.keys()))
        st.session_state["selected_model"] = selected
        cm = get_confusion_matrix(models[selected], st.session_state["X_test"], st.session_state["y_test"])
        fig = px.imshow(
            cm, text_auto=True,
            x=["Predicted: No", "Predicted: Yes"],
            y=["Actual: No", "Actual: Yes"],
            color_continuous_scale="Blues",
            template=PLOTLY_TEMPLATE, title=f"Confusion Matrix — {selected}"
        )
        fig.update_traces(textfont_size=16)
        st.plotly_chart(fig, use_container_width=True)

        # ── Classification report
        section_header("📋 Classification Report")
        cr = get_classification_report(models[selected], st.session_state["X_test"], st.session_state["y_test"])
        st.code(cr, language="text")

        # ── Cross-validation
        section_header("🔄 Cross-Validation F1 Scores")
        cv_df = metrics_df[["Model", "CV F1 Mean", "CV F1 Std"]].copy()
        fig = go.Figure()
        for i, row in cv_df.iterrows():
            fig.add_trace(go.Bar(
                name=row["Model"],
                x=[row["Model"]],
                y=[row["CV F1 Mean"]],
                error_y=dict(type="data", array=[row["CV F1 Std"]], visible=True),
                marker_color=COLOR_SEQ[i]
            ))
        fig.update_layout(template=PLOTLY_TEMPLATE, title="5-Fold CV F1 Score (± Std Dev)",
                          showlegend=True, yaxis=dict(range=[0, 1]))
        st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────
# SECTION 5: FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────
elif section == "🎯 Feature Importance":
    st.title("🎯 Feature Importance")

    if st.session_state["importance_data"] is None:
        st.warning("Train models first.")
        st.stop()

    importance_data = st.session_state["importance_data"]

    for model_name, imp_df in importance_data.items():
        section_header(f"📊 {model_name}")
        c1, c2 = st.columns([2, 1])
        with c1:
            fig = px.bar(
                imp_df, x="Importance", y="Feature",
                orientation="h", color="Importance",
                color_continuous_scale="Blues",
                template=PLOTLY_TEMPLATE,
                title=f"Top Features — {model_name}"
            )
            fig.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.dataframe(imp_df.head(10), use_container_width=True, hide_index=True)
        st.markdown("---")


# ─────────────────────────────────────────────────────────────────
# SECTION 6: BUSINESS INSIGHTS
# ─────────────────────────────────────────────────────────────────
elif section == "💡 Business Insights":
    st.title("💡 Business Insights")

    if st.session_state["clean_df"] is None:
        st.warning("Run Data Cleaning first.")
        st.stop()

    df = st.session_state["clean_df"]

    # Generate predictions if available for insights
    if st.session_state.get("predictions_df") is None and st.session_state.get("models"):
        models = st.session_state["models"]
        best_model_name = st.session_state["metrics_df"].iloc[0]["Model"]
        model = models[best_model_name]
        scaler = st.session_state["scaler"]
        feature_names = st.session_state["feature_names"]
        X_raw = df[feature_names]
        preds_df = generate_predictions(model, scaler, X_raw, feature_names)
        st.session_state["predictions_df"] = preds_df

    preds_df = st.session_state.get("predictions_df", df)

    if st.session_state.get("insights") is None:
        insights = generate_business_insights(df, preds_df)
        st.session_state["insights"] = insights
    else:
        insights = st.session_state["insights"]

    # Display insight cards
    cols = st.columns(2)
    for i, insight in enumerate(insights):
        with cols[i % 2]:
            insight_card(insight["title"], insight["value"], insight["detail"])

    # ── Response by Education
    section_header("🎓 Response Rate by Education Level")
    if "Education" in df.columns and "Response" in df.columns:
        edu_map_rev = {0: "Undergraduate", 1: "Graduate", 2: "Postgraduate"}
        plot_df = df.copy()
        plot_df["Education_Label"] = plot_df["Education"].map(edu_map_rev).fillna("Unknown")
        edu_resp = plot_df.groupby("Education_Label")["Response"].mean().reset_index()
        edu_resp.columns = ["Education", "Response Rate"]
        edu_resp["Response Rate (%)"] = (edu_resp["Response Rate"] * 100).round(1)
        fig = px.bar(edu_resp, x="Education", y="Response Rate (%)",
                     color="Response Rate (%)", color_continuous_scale="Blues",
                     template=PLOTLY_TEMPLATE, title="Response Rate by Education Level",
                     text="Response Rate (%)")
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    # ── Spending vs Response
    section_header("💳 Total Spending Distribution by Response")
    if "Total_Spending" in df.columns and "Response" in df.columns:
        fig = px.histogram(df, x="Total_Spending", color="Response",
                           barmode="overlay", opacity=0.7,
                           color_discrete_sequence=["#7F8C8D", "#27AE60"],
                           template=PLOTLY_TEMPLATE,
                           title="Total Spending Distribution — Responders vs Non-Responders",
                           labels={"Response": "Responded (0=No, 1=Yes)"})
        st.plotly_chart(fig, use_container_width=True)

    # ── Family size vs response
    section_header("👨‍👩‍👧 Family Size vs Response Rate")
    if "Family_Size" in df.columns and "Response" in df.columns:
        fam_resp = df.groupby("Family_Size")["Response"].mean().reset_index()
        fam_resp.columns = ["Family Size", "Response Rate"]
        fam_resp["Response Rate (%)"] = (fam_resp["Response Rate"] * 100).round(1)
        fig = px.bar(fam_resp, x="Family Size", y="Response Rate (%)",
                     color="Response Rate (%)", color_continuous_scale="Blues",
                     template=PLOTLY_TEMPLATE, title="Response Rate by Family Size",
                     text="Response Rate (%)")
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────
# SECTION 7: PREDICTIONS & DOWNLOADS
# ─────────────────────────────────────────────────────────────────
elif section == "📥 Predictions & Downloads":
    st.title("📥 Predictions & Downloads")

    if st.session_state["models"] is None:
        st.warning("Train models first.")
        st.stop()

    df = st.session_state["clean_df"]
    models = st.session_state["models"]
    metrics_df = st.session_state["metrics_df"]
    scaler = st.session_state["scaler"]
    feature_names = st.session_state["feature_names"]
    best_model_name = metrics_df.iloc[0]["Model"]

    selected_model_name = st.selectbox(
        "Select model for predictions",
        list(models.keys()),
        index=list(models.keys()).index(best_model_name)
    )
    model = models[selected_model_name]

    if st.button("▶ Generate Predictions", type="primary"):
        with st.spinner("Generating predictions..."):
            try:
                X_raw = df[feature_names]
                preds_df = generate_predictions(model, scaler, X_raw, feature_names)
                st.session_state["predictions_df"] = preds_df
                insights = generate_business_insights(df, preds_df)
                st.session_state["insights"] = insights
                st.success("✅ Predictions generated.")
            except Exception as e:
                st.error(f"Prediction failed: {e}")

    if st.session_state["predictions_df"] is not None:
        preds_df = st.session_state["predictions_df"]

        # Summary stats
        section_header("📊 Prediction Summary")
        c1, c2, c3, c4 = st.columns(4)
        with c1: metric_card("Total Customers", f"{len(preds_df):,}")
        with c2:
            high = len(preds_df[preds_df["Segment"] == "High Priority"])
            metric_card("High Priority", f"{high:,}", f"{high/len(preds_df)*100:.1f}%")
        with c3:
            mid = len(preds_df[preds_df["Segment"] == "Medium Priority"])
            metric_card("Medium Priority", f"{mid:,}", f"{mid/len(preds_df)*100:.1f}%")
        with c4:
            low = len(preds_df[preds_df["Segment"] == "Low Priority"])
            metric_card("Low Priority", f"{low:,}", f"{low/len(preds_df)*100:.1f}%")

        # Segment pie
        section_header("🎯 Customer Segmentation")
        seg_counts = preds_df["Segment"].value_counts().reset_index()
        seg_counts.columns = ["Segment", "Count"]
        c1, c2 = st.columns(2)
        with c1:
            fig = px.pie(seg_counts, names="Segment", values="Count",
                         color_discrete_sequence=["#27AE60", "#F39C12", "#E74C3C"],
                         template=PLOTLY_TEMPLATE, title="Customer Segments Distribution")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.histogram(preds_df, x="Response_Probability", nbins=30,
                               color_discrete_sequence=["#2E75B6"],
                               template=PLOTLY_TEMPLATE,
                               title="Distribution of Response Probabilities")
            st.plotly_chart(fig, use_container_width=True)

        # Predictions table
        section_header("📋 Predictions Preview")
        display_cols = feature_names[:6] + ["Predicted_Response", "Response_Probability", "Segment"]
        display_cols = [c for c in display_cols if c in preds_df.columns]
        st.dataframe(preds_df[display_cols].head(100), use_container_width=True, height=350)

        # ── DOWNLOAD: Predictions CSV
        section_header("📥 Downloads")
        csv_buf = io.StringIO()
        preds_df.to_csv(csv_buf, index=False)
        csv_bytes = csv_buf.getvalue().encode("utf-8")

        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                label="⬇️ Download Predictions CSV",
                data=csv_bytes,
                file_name="campaign_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )

        # ── DOWNLOAD: PDF Report
        with c2:
            if st.button("🔄 Generate PDF Report", use_container_width=True, type="secondary"):
                with st.spinner("Generating PDF..."):
                    try:
                        best_auc = metrics_df.iloc[0]["ROC-AUC"]
                        meta = {
                            "date": pd.Timestamp.now().strftime("%B %d, %Y"),
                            "total_records": len(df),
                            "feature_count": len(feature_names),
                            "best_model": best_model_name,
                            "best_auc": best_auc,
                        }
                        pdf_bytes = generate_pdf_report(
                            cleaning_report=st.session_state["cleaning_report"],
                            metrics_df=metrics_df,
                            importance_data=st.session_state["importance_data"],
                            insights=st.session_state["insights"] or [],
                            predictions_df=preds_df,
                            meta=meta,
                        )
                        st.session_state["pdf_bytes"] = pdf_bytes
                        st.success("✅ PDF ready.")
                    except Exception as e:
                        st.error(f"PDF generation failed: {e}")

        if st.session_state.get("pdf_bytes"):
            st.download_button(
                label="⬇️ Download PDF Report",
                data=st.session_state["pdf_bytes"],
                file_name="campaign_intelligence_report.pdf",
                mime="application/pdf",
                use_container_width=True
            )


# ─────────────────────────────────────────────────────────────────
# SECTION 8: POWER BI INTEGRATION
# ─────────────────────────────────────────────────────────────────
elif section == "🔗 Power BI Integration":
    st.title("🔗 Power BI Integration Guide")

    st.markdown("""
    This section provides everything you need to plug the predictions output into Power BI
    for a production-grade marketing dashboard.
    """)

    steps = [
        {
            "num": "01",
            "title": "Export Predictions CSV",
            "body": "Go to **Predictions & Downloads** → Generate Predictions → Download Predictions CSV. "
                    "The file contains all features plus `Predicted_Response`, `Response_Probability`, and `Segment`.",
        },
        {
            "num": "02",
            "title": "Load into Power BI Desktop",
            "body": "Open Power BI Desktop → **Get Data** → **Text/CSV** → Select your CSV. "
                    "In the Transform step, verify:\n- `Response_Probability` is Decimal Number\n"
                    "- `Predicted_Response` is Whole Number\n- `Segment` is Text",
        },
        {
            "num": "03",
            "title": "Recommended Visuals",
            "body": "• **Donut Chart** — Segment distribution (High/Medium/Low)\n"
                    "• **Stacked Bar** — Segment by Age Group\n"
                    "• **Scatter Plot** — Income vs Response Probability\n"
                    "• **KPI Card** — Average Response Probability\n"
                    "• **Matrix** — Spending by Segment",
        },
        {
            "num": "04",
            "title": "DAX Measures",
            "body": None,
        },
        {
            "num": "05",
            "title": "Slicers to Add",
            "body": "Add slicers for: `Segment`, `Education`, `Marital_Status`, `Age` (range), `Income` (range).",
        },
        {
            "num": "06",
            "title": "Refresh Strategy",
            "body": "Publish to **Power BI Service** → Settings → Scheduled Refresh. "
                    "Store your CSV in **OneDrive** or **SharePoint** and point Power BI to that path "
                    "for automatic refresh when new predictions are generated.",
        },
    ]

    for step in steps:
        st.markdown(f"""
        <div class='pbi-step'>
            <strong style='color:#2E75B6;font-size:13px;'>Step {step['num']}: {step['title']}</strong>
        </div>
        """, unsafe_allow_html=True)

        if step["body"]:
            st.markdown(step["body"])

        if step["num"] == "04":
            dax_measures = {
                "Response Rate": "DIVIDE(COUNTROWS(FILTER('Predictions', 'Predictions'[Predicted_Response] = 1)), COUNTROWS('Predictions'))",
                "High Priority %": "DIVIDE(COUNTROWS(FILTER('Predictions', 'Predictions'[Segment] = \"High Priority\")), COUNTROWS('Predictions'))",
                "Avg Response Probability": "AVERAGE('Predictions'[Response_Probability])",
                "High Priority Avg Probability": "CALCULATE(AVERAGE('Predictions'[Response_Probability]), 'Predictions'[Segment] = \"High Priority\")",
                "Uplift vs Random": "DIVIDE([Avg Response Probability] - COUNTROWS(FILTER('Predictions', 'Predictions'[Predicted_Response]=1)) / COUNTROWS('Predictions'), COUNTROWS(FILTER('Predictions', 'Predictions'[Predicted_Response]=1)) / COUNTROWS('Predictions'))",
            }
            for measure_name, formula in dax_measures.items():
                st.markdown(f"**{measure_name}**")
                st.code(formula, language="text")

        st.markdown("")

    # Schema reference
    section_header("📋 Output CSV Schema Reference")
    schema = pd.DataFrame({
        "Column": ["Predicted_Response", "Response_Probability", "Segment", "Income", "Age",
                   "Total_Spending", "Total_Purchases", "Total_Campaigns_Accepted"],
        "Type": ["Integer (0/1)", "Float (0–1)", "Text", "Float", "Integer",
                 "Float", "Integer", "Integer"],
        "Description": [
            "Binary prediction: 1 = will respond, 0 = will not",
            "Model confidence score",
            "High/Medium/Low Priority segment",
            "Annual household income",
            "Customer age",
            "Total amount spent across all categories",
            "Total purchases across all channels",
            "Number of prior campaign acceptances",
        ]
    })
    st.dataframe(schema, use_container_width=True, hide_index=True)

    # Recommended dashboard layout image description
    section_header("🖼 Recommended Dashboard Layout")
    st.markdown("""
    ```
    ┌────────────────────────────────────────────────────────────────┐
    │  MARKETING CAMPAIGN INTELLIGENCE DASHBOARD                     │
    │  Filters: [Segment ▼] [Education ▼] [Age Range] [Income]      │
    ├──────────────┬───────────────────────┬───────────────────────  │
    │  KPI Cards   │  Segment Donut        │  ROC Summary Card       │
    │  - Total     │                       │  - Best AUC             │
    │  - High Pri  │                       │  - F1 Score             │
    │  - Resp Rate │                       │                         │
    ├──────────────┴───────────────────────┴─────────────────────────│
    │  Scatter: Income vs Response Probability (color = Segment)     │
    ├──────────────────────────────┬─────────────────────────────────│
    │  Bar: Spending by Segment    │  Bar: Segment by Age Group      │
    ├──────────────────────────────┴─────────────────────────────────│
    │  Table: Top 50 High Priority Customers (sorted by Probability) │
    └────────────────────────────────────────────────────────────────┘
    ```
    """)
