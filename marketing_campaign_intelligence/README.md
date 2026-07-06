# Marketing Campaign Intelligence Platform

A full Streamlit-based Machine Learning application for analyzing and predicting customer responses to marketing campaigns, built on the **Customer Personality Analysis** dataset from Kaggle.

---

## What It Does

| Feature | Detail |
|---|---|
| Upload CSV | Comma or tab-separated, auto-detected |
| Data Cleaning | Outlier removal, imputation, feature engineering |
| EDA | 10+ interactive Plotly charts |
| ML Models | Logistic Regression, Decision Tree, Random Forest |
| Model Comparison | Accuracy, Precision, Recall, F1, ROC-AUC, 5-fold CV |
| ROC Curves | All models on one chart |
| Confusion Matrix | Per model, interactive |
| Feature Importance | Top 15 features per model |
| Business Insights | 6+ auto-generated insights with values |
| Predictions CSV | All features + probability + segment label |
| PDF Report | Cover page, cleaning summary, model table, insights, segments |
| Power BI Guide | DAX measures, visual recommendations, schema reference |

---

## Quick Start

### 1. Clone or copy the project folder

```
marketing_campaign_intelligence/
├── app.py
├── ml_model.py
├── report_generator.py
├── requirements.txt
└── README.md
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Get the dataset

Download from Kaggle: [Customer Personality Analysis](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis)

File: `marketing_campaign.csv` or the tab-separated `.txt` version.

### 4. Run the app

```bash
streamlit run app.py
```

---

## Project Structure

### `app.py`
Main Streamlit application. Handles all UI, navigation, session state, and Plotly charts. Eight sections accessible from the sidebar.

### `ml_model.py`
Complete ML pipeline:
- `clean_data()` — cleaning, engineering, encoding
- `prepare_features()` — train/test split + scaling
- `train_models()` — fits LR, DT, RF
- `evaluate_models()` — full metrics including cross-validation
- `get_feature_importance()` — works for both coefficient and tree-based models
- `generate_predictions()` — outputs probabilities + segments
- `generate_business_insights()` — auto-computed facts from data

### `report_generator.py`
PDF generation using ReportLab. Styled with a branded color scheme. Sections: cover page, cleaning summary, model comparison, feature importance, business insights, prediction segments, Power BI guide.

---

## Feature Engineering Applied

Starting from raw dataset columns, the pipeline creates:

| Engineered Feature | Source |
|---|---|
| `Age` | `2024 - Year_Birth` |
| `Total_Spending` | Sum of all `Mnt*` columns |
| `Total_Purchases` | Sum of all `*Purchases` columns |
| `Total_Campaigns_Accepted` | Sum of `AcceptedCmp1–5` |
| `Children` | `Kidhome + Teenhome` |
| `Family_Size` | Marital status + children |
| `Customer_Tenure_Days` | Days from enrollment to 2014-12-31 |
| `Enrollment_Year` | From `Dt_Customer` |

---

## Models Used

| Model | Key Parameters |
|---|---|
| Logistic Regression | `max_iter=1000`, `class_weight=balanced` |
| Decision Tree | `max_depth=6`, `min_samples_split=20`, `class_weight=balanced` |
| Random Forest | `n_estimators=200`, `max_depth=8`, `class_weight=balanced` |

`class_weight=balanced` handles the class imbalance (~85% no-response) without oversampling.

---

## Prediction Segments

| Segment | Response Probability |
|---|---|
| High Priority | ≥ 70% |
| Medium Priority | 40% – 69% |
| Low Priority | < 40% |

---

## Power BI Integration

After downloading predictions CSV:

1. Load CSV into Power BI Desktop (Get Data → Text/CSV)
2. Create DAX measures (see app's Power BI section for exact formulas)
3. Build: Segment donut, income vs probability scatter, spending matrix, KPI cards
4. Publish and schedule refresh via OneDrive/SharePoint

---

## Requirements

```
streamlit==1.35.0
pandas==2.2.2
numpy==1.26.4
scikit-learn==1.5.0
plotly==5.22.0
matplotlib==3.9.0
seaborn==0.13.2
reportlab==4.2.0
Pillow==10.3.0
openpyxl==3.1.4
kaleido==0.2.1
```

---

## Known Limitations

- PDF charts are text/table-based. Plotly chart images require `kaleido` — install it if you want to embed rendered charts in the PDF (add chart export code in `report_generator.py` using `fig.write_image()`).
- The dataset has class imbalance (~85:15). Balanced class weights partially address this but ROC-AUC and F1 are more meaningful metrics than accuracy for this problem.
- Feature encoding is label-encoding. For production, consider target encoding for high-cardinality categoricals.

---

## License

For educational and portfolio use.
