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