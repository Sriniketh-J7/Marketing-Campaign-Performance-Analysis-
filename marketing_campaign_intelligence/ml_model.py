"""
ml_model.py
Machine learning pipeline for Marketing Campaign Intelligence Platform.
Handles data cleaning, feature engineering, model training, evaluation, and predictions.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────
# DATA CLEANING
# ─────────────────────────────────────────────────────────────────

def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Clean the Customer Personality Analysis dataset.
    Returns cleaned dataframe and a report dict summarizing changes.
    """
    report = {}
    original_shape = df.shape
    df = df.copy()

    # Standardize column names
    df.columns = df.columns.str.strip().str.replace(" ", "_")

    # ── Drop duplicates
    before = len(df)
    df.drop_duplicates(inplace=True)
    report["duplicates_removed"] = before - len(df)

    # ── Drop near-useless columns (IDs, constant columns)
    cols_to_drop = []
    if "ID" in df.columns:
        cols_to_drop.append("ID")
    for col in df.columns:
        if df[col].nunique() <= 1:
            cols_to_drop.append(col)
    df.drop(columns=cols_to_drop, inplace=True, errors="ignore")
    report["columns_dropped"] = cols_to_drop

    # ── Parse Dt_Customer to datetime and derive enrollment year/tenure
    if "Dt_Customer" in df.columns:
        df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True, errors="coerce")
        df["Enrollment_Year"] = df["Dt_Customer"].dt.year
        df["Customer_Tenure_Days"] = (pd.Timestamp("2014-12-31") - df["Dt_Customer"]).dt.days
        df.drop(columns=["Dt_Customer"], inplace=True)

    # ── Engineer Age from Year_Birth
    if "Year_Birth" in df.columns:
        df["Age"] = 2024 - df["Year_Birth"]
        # Remove extreme outliers (born before 1920 or implying age > 100)
        df = df[df["Age"].between(18, 100)]
        df.drop(columns=["Year_Birth"], inplace=True)

    # ── Fix Income: remove outliers using IQR
    if "Income" in df.columns:
        before_income = len(df)
        df["Income"] = pd.to_numeric(df["Income"], errors="coerce")
        Q1, Q3 = df["Income"].quantile(0.25), df["Income"].quantile(0.75)
        IQR = Q3 - Q1
        df = df[df["Income"].between(Q1 - 3 * IQR, Q3 + 3 * IQR) | df["Income"].isna()]
        report["income_outliers_removed"] = before_income - len(df)

    # ── Simplify Marital_Status
    if "Marital_Status" in df.columns:
        mapping = {
            "Married": "Partner", "Together": "Partner",
            "Single": "Single", "Divorced": "Single",
            "Widow": "Single", "Alone": "Single", "YOLO": "Single", "Absurd": "Single"
        }
        df["Marital_Status"] = df["Marital_Status"].map(mapping).fillna("Single")

    # ── Simplify Education
    if "Education" in df.columns:
        edu_map = {
            "Basic": "Undergraduate", "2n Cycle": "Undergraduate",
            "Graduation": "Graduate", "Master": "Postgraduate",
            "PhD": "Postgraduate"
        }
        df["Education"] = df["Education"].map(edu_map).fillna("Graduate")

    # ── Engineer total spending
    spend_cols = [c for c in df.columns if c.startswith("Mnt")]
    if spend_cols:
        df["Total_Spending"] = df[spend_cols].sum(axis=1)

    # ── Engineer total purchases
    purchase_cols = [c for c in df.columns if "Purchases" in c and c != "NumWebPurchases"]
    all_purchase_cols = [c for c in df.columns if "Purchases" in c]
    if all_purchase_cols:
        df["Total_Purchases"] = df[all_purchase_cols].sum(axis=1)

    # ── Engineer total campaigns accepted (excluding target if present)
    campaign_cols = [c for c in df.columns if c.startswith("AcceptedCmp") and c != "Response"]
    if campaign_cols:
        df["Total_Campaigns_Accepted"] = df[campaign_cols].sum(axis=1)

    # ── Engineer family size
    kids_cols = [c for c in ["Kidhome", "Teenhome"] if c in df.columns]
    if kids_cols:
        df["Children"] = df[kids_cols].sum(axis=1)
        df["Family_Size"] = df.get("Marital_Status", pd.Series(["Single"] * len(df))).map(
            {"Partner": 2, "Single": 1}
        ).fillna(1) + df["Children"]

    # ── Handle missing values
    missing_before = df.isnull().sum().sum()
    num_cols = df.select_dtypes(include=np.number).columns
    cat_cols = df.select_dtypes(include="object").columns
    if len(num_cols) > 0:
        num_imputer = SimpleImputer(strategy="median")
        df[num_cols] = num_imputer.fit_transform(df[num_cols])
    if len(cat_cols) > 0:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])
    report["missing_values_imputed"] = int(missing_before)

    # ── Encode categoricals
    le = LabelEncoder()
    for col in df.select_dtypes(include="object").columns:
        df[col] = le.fit_transform(df[col].astype(str))

    report["original_shape"] = original_shape
    report["cleaned_shape"] = df.shape

    return df, report


# ─────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING & SPLIT
# ─────────────────────────────────────────────────────────────────

def prepare_features(df: pd.DataFrame, target_col: str = "Response") -> tuple:
    """
    Split features and target, scale features.
    Returns X_train, X_test, y_train, y_test, feature_names, scaler.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    # Drop leaky columns: individual campaign columns if total already engineered
    cols_to_exclude = [c for c in df.columns if c.startswith("AcceptedCmp")]
    X = df.drop(columns=[target_col] + cols_to_exclude, errors="ignore")
    y = df[target_col]

    # Keep only numeric features (encoding already done)
    X = X.select_dtypes(include=np.number)
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, feature_names, scaler, X_train, X_test


# ─────────────────────────────────────────────────────────────────
# MODEL TRAINING
# ─────────────────────────────────────────────────────────────────

def train_models(X_train, y_train) -> dict:
    """
    Train Logistic Regression, Decision Tree, and Random Forest.
    Returns dict of {model_name: fitted_model}.
    """
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42, class_weight="balanced"
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_split=20, random_state=42, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_split=10,
            random_state=42, class_weight="balanced", n_jobs=-1
        ),
    }

    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained[name] = model

    return trained


# ─────────────────────────────────────────────────────────────────
# MODEL EVALUATION
# ─────────────────────────────────────────────────────────────────

def evaluate_models(models: dict, X_train, X_test, y_train, y_test) -> pd.DataFrame:
    """
    Evaluate all models and return a comparison dataframe.
    """
    results = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")

        results.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1 Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4) if y_prob is not None else None,
            "CV F1 Mean": round(cv_scores.mean(), 4),
            "CV F1 Std": round(cv_scores.std(), 4),
        })

    return pd.DataFrame(results).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)


def get_confusion_matrix(model, X_test, y_test) -> np.ndarray:
    y_pred = model.predict(X_test)
    return confusion_matrix(y_test, y_pred)


def get_classification_report(model, X_test, y_test) -> str:
    y_pred = model.predict(X_test)
    return classification_report(y_test, y_pred, target_names=["No Response", "Response"])


def get_roc_data(models: dict, X_test, y_test) -> dict:
    """Return FPR, TPR, AUC for each model (for ROC curve plotting)."""
    from sklearn.metrics import roc_curve
    roc_data = {}
    for name, model in models.items():
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc = roc_auc_score(y_test, y_prob)
            roc_data[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": round(auc, 4)}
    return roc_data


# ─────────────────────────────────────────────────────────────────
# FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────

def get_feature_importance(models: dict, feature_names: list) -> dict:
    """
    Extract feature importances for each model.
    Returns dict of {model_name: DataFrame with Feature, Importance}.
    """
    importance_data = {}

    for name, model in models.items():
        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
        elif hasattr(model, "coef_"):
            imp = np.abs(model.coef_[0])
        else:
            continue

        df_imp = pd.DataFrame({
            "Feature": feature_names,
            "Importance": imp
        }).sort_values("Importance", ascending=False).head(15).reset_index(drop=True)
        importance_data[name] = df_imp

    return importance_data


# ─────────────────────────────────────────────────────────────────
# PREDICTIONS
# ─────────────────────────────────────────────────────────────────

def generate_predictions(model, scaler, X_raw: pd.DataFrame, feature_names: list) -> pd.DataFrame:
    """
    Generate predictions + probabilities on the full dataset.
    X_raw: unscaled feature dataframe with same columns as training.
    """
    X = X_raw[feature_names].copy()
    X_scaled = scaler.transform(X)
    preds = model.predict(X_scaled)
    probs = model.predict_proba(X_scaled)[:, 1] if hasattr(model, "predict_proba") else None

    result = X_raw.copy()
    result["Predicted_Response"] = preds
    result["Response_Probability"] = np.round(probs, 4) if probs is not None else None
    result["Segment"] = result["Response_Probability"].apply(
        lambda p: "High Priority" if p >= 0.7
        else ("Medium Priority" if p >= 0.4 else "Low Priority")
    )
    return result


# ─────────────────────────────────────────────────────────────────
# BUSINESS INSIGHTS
# ─────────────────────────────────────────────────────────────────

def generate_business_insights(df: pd.DataFrame, predictions_df: pd.DataFrame) -> list[dict]:
    """
    Generate actionable business insights from cleaned data and predictions.
    Returns list of insight dicts: {title, value, detail, type}.
    """
    insights = []

    # Response rate
    if "Response" in df.columns:
        response_rate = df["Response"].mean() * 100
        insights.append({
            "title": "Overall Campaign Response Rate",
            "value": f"{response_rate:.1f}%",
            "detail": f"{int(df['Response'].sum())} customers responded out of {len(df)}.",
            "type": "metric"
        })

    # High-value segment
    if "Response_Probability" in predictions_df.columns:
        high_priority = predictions_df[predictions_df["Segment"] == "High Priority"]
        insights.append({
            "title": "High-Priority Targets Identified",
            "value": str(len(high_priority)),
            "detail": f"{len(high_priority)/len(predictions_df)*100:.1f}% of customers have ≥70% response probability.",
            "type": "metric"
        })

    # Income vs spending
    if "Income" in df.columns and "Total_Spending" in df.columns:
        corr = df["Income"].corr(df["Total_Spending"])
        insights.append({
            "title": "Income-Spending Correlation",
            "value": f"{corr:.2f}",
            "detail": "High correlation means higher-income customers are your biggest spenders. Target them first.",
            "type": "insight"
        })

    # Campaign acceptance trend
    if "Total_Campaigns_Accepted" in df.columns and "Response" in df.columns:
        avg_prior = df.groupby("Response")["Total_Campaigns_Accepted"].mean()
        if 0 in avg_prior and 1 in avg_prior:
            insights.append({
                "title": "Prior Campaign Acceptance (Responders vs Non)",
                "value": f"{avg_prior[1]:.2f} vs {avg_prior[0]:.2f}",
                "detail": "Customers who accepted prior campaigns are far more likely to respond again. Prioritize re-engagement.",
                "type": "insight"
            })

    # Age group
    if "Age" in df.columns and "Response" in df.columns:
        df["Age_Group"] = pd.cut(df["Age"], bins=[0, 30, 45, 60, 100],
                                  labels=["<30", "30-45", "45-60", "60+"])
        best_age = df.groupby("Age_Group", observed=True)["Response"].mean().idxmax()
        insights.append({
            "title": "Highest-Responding Age Group",
            "value": str(best_age),
            "detail": f"Age group {best_age} has the highest campaign response rate.",
            "type": "insight"
        })

    # Spending category
    mnt_cols = [c for c in df.columns if c.startswith("Mnt")]
    if mnt_cols and "Response" in df.columns:
        cat_response = {col: df.groupby("Response")[col].mean() for col in mnt_cols}
        top_category = max(mnt_cols, key=lambda c: df.groupby("Response")[c].mean().get(1, 0) - df.groupby("Response")[c].mean().get(0, 0))
        insights.append({
            "title": "Top Spending Category for Responders",
            "value": top_category.replace("Mnt", ""),
            "detail": f"Responders spend significantly more on {top_category.replace('Mnt', '')}. Use this in messaging.",
            "type": "insight"
        })

    # Recency
    if "Recency" in df.columns and "Response" in df.columns:
        avg_recency = df.groupby("Response")["Recency"].mean()
        if 0 in avg_recency and 1 in avg_recency:
            insights.append({
                "title": "Avg. Days Since Last Purchase (Responders vs Non)",
                "value": f"{avg_recency[1]:.0f} vs {avg_recency[0]:.0f}",
                "detail": "Lower recency = more recently active. Recency does/doesn't strongly differentiate responders.",
                "type": "insight"
            })

    return insights
