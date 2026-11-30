# Boundary — IPL Score Intelligence

A redesigned Streamlit dashboard for exploring historical IPL scoring patterns and predicting a first-innings total from the current match situation.

## Features

- Dark, responsive analytics interface with animated cards and micro-interactions
- First-innings score prediction using batting/bowling teams and live innings state
- Interactive Plotly charts and team-level historical analytics
- Reproducible model training with held-out evaluation metrics
- Clear validation for team selection, over notation and last-five-over inputs

## Project structure

```text
IPLScorePredictor/
├── app.py                         # Streamlit UI and pages
├── train_model.py                 # Train and save the model
├── requirements.txt               # Runtime dependencies
├── README.md
├── src/
│   └── model.py                   # Data preparation, training and inference helpers
├── data/
│   └── raw/ipl_ball_by_ball.csv   # Original historical dataset
├── artifacts/
│   └── ipl_score_model.joblib     # Generated model artifact
├── assets/
│   └── original_app_demo.gif      # Original project demo
└── notebooks/archive/
    └── ipl_score_prediction_original.ipynb
```

## Setup

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

The first training run creates `artifacts/ipl_score_model.joblib`. Keep this artifact when deploying so the app does not retrain at startup.

## Model and data notes

The original notebook's eight-team filtering and five-over minimum are retained. The model uses a Random Forest regressor and one-hot encodes team names. Training uses an 80/20 random train/test split with a fixed random seed; the app displays MAE, RMSE and R² from that holdout split.

The included dataset covers 2008–2020. Predictions are estimates from historical data and should not be interpreted as guarantees. The original notebook is preserved under `notebooks/archive/` for reproducibility.
