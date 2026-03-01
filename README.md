# Telco Customer Churn Prediction

End-to-end ML project to predict customer churn and recommend retention actions.

## Demo
[<image-card alt="Open in Streamlit" src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" ></image-card>](https://your-streamlit-link)

## Results
- Best model: XGBoost
- ROC-AUC: 0.85
- Recall (churn class): 0.78 at business-friendly threshold

## Structure
- `notebooks/` → EDA and experiments
- `src/` → clean, modular code
- `app/` → interactive dashboard

## How to run
1. `pip install -r requirements.txt`
2. `streamlit run app/streamlit_app.py`

## Exploratory Data Analysis Highlights

### Churn is ~27% (mild imbalance)
![Churn Distribution](./reports/figures/01_churn_distribution.png)

### Tenure is the strongest single predictor
![Tenure vs Churn](./reports/figures/02_tenure_by_churn.png)

###

### Contract type has massive impact
![Key Categories vs Churn](./reports/figures/04_key_categorical_vs_churn.png)

(Full EDA notebook → [notebooks/01_eda_and_data_understanding.ipynb](notebooks/01_eda_and_data_understanding.ipynb))

## Model Evaluation

- 5-Fold Stratified Cross-Validation: **ROC-AUC: **0.8392 +- 0.0107** **
- Best decision threshold: **0.545** (chosen by maximizing F1-score)