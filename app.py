from fastapi import FastAPI
import pandas as pd
import joblib
from prepare import preparer_donnees

app = FastAPI(title="Sleep Stress Prediction API")

model = joblib.load("Model.pkl")
features_attendues = joblib.load("features.pkl")  # liste des 20 colonnes

@app.get("/")
def home():
    return {"message": "API de prédiction du Stress Level opérationnelle 🚀"}

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    df_prepared = preparer_donnees(df)

    # 🔑 Forcer les mêmes colonnes que pendant l'entraînement
    df_prepared = df_prepared.reindex(columns=features_attendues, fill_value=0)

    prediction = model.predict(df_prepared)[0]
    return {"stress_level_predit": round(float(prediction), 2)}
