"""Training and inference helpers for the IPL first-innings score model."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "ipl_ball_by_ball.csv"
MODEL_PATH = ROOT / "artifacts" / "ipl_score_model.joblib"
TEAMS = [
    "Chennai Super Kings", "Delhi Daredevils", "Kings XI Punjab",
    "Kolkata Knight Riders", "Mumbai Indians", "Rajasthan Royals",
    "Royal Challengers Bangalore", "Sunrisers Hyderabad",
]
FEATURES = ["bat_team", "bowl_team", "runs", "wickets", "overs", "runs_last_5", "wickets_last_5"]
NUMERIC = ["runs", "wickets", "overs", "runs_last_5", "wickets_last_5"]


def load_training_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["bat_team"].isin(TEAMS) & df["bowl_team"].isin(TEAMS)].copy()
    df = df[df["overs"] >= 5.0]
    return df[FEATURES + ["total"]].dropna()


def train_and_save(path: Path = DATA_PATH, model_path: Path = MODEL_PATH):
    df = load_training_data(path)
    X, y = df[FEATURES], df["total"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    prep = ColumnTransformer([
        ("teams", OneHotEncoder(handle_unknown="ignore"), ["bat_team", "bowl_team"]),
        ("numbers", "passthrough", NUMERIC),
    ])
    model = Pipeline([
        ("preprocess", prep),
        ("regressor", RandomForestRegressor(
            n_estimators=80, max_depth=22, min_samples_leaf=2,
            n_jobs=-1, random_state=42
        )),
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "rows_used": int(len(df)),
        "mae": round(float(mean_absolute_error(y_test, pred)), 2),
        "rmse": round(float(mean_squared_error(y_test, pred) ** 0.5), 2),
        "r2": round(float(r2_score(y_test, pred)), 4),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "metrics": metrics, "teams": TEAMS}, model_path)
    return metrics


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file is missing. Run `python train_model.py` from the project root first."
        )
    return joblib.load(MODEL_PATH)
