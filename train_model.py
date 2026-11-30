from src.model import train_and_save

if __name__ == "__main__":
    metrics = train_and_save()
    print("Model trained and saved to artifacts/ipl_score_model.joblib")
    for key, value in metrics.items():
        print(f"{key}: {value}")
