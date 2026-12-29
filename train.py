import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import mlflow.sklearn
import mlflow

pf = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")

# 1. Supprimer la colonne innutile
pf = pf.drop("Person ID", axis=1)

# 2. Transformer Blood Pressure en 2 colonnes
pf[["BP_Systolic", "BP_Diastolic"]] = pf["Blood Pressure"].str.split("/", expand=True)

pf["BP_Systolic"] = pd.to_numeric(pf["BP_Systolic"])
pf["BP_Diastolic"] = pd.to_numeric(pf["BP_Diastolic"])

pf = pf.drop("Blood Pressure", axis=1)

# 3. Transformer les donnees de texte en chiffres
pf = pd.get_dummies(pf, columns=["Gender", "Occupation", "BMI Category"], drop_first=True)

# 4. Separer les features de label:
label = pf["Stress Level"]
feats = pf.drop("Stress Level", axis=1)

feat_train, feat_test, label_train, label_test = train_test_split(feats, label, test_size=0.2, random_state=42)

# 5.Creer le model
model = RandomForestRegressor(n_estimators=100, random_state=42)

model.fit(feat_train, label_train)

prediction = model.predict(feat_test)


# Demarrage de l'experience avec MLflof
mlflow.set_experiment("sleep-stress-prediction")

with mlflow.start_run():
    n_estimators = 100
    model = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
    model.fit(feat_train, label_train)
    prediction = model.predict(feat_test)

    mae = mean_absolute_error(label_test, prediction)
    r2s = r2_score(label_test, prediction)

    # Enregistrer les paramètres et les métriques
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2", r2s)

    # Enregistrer le modèle
    mlflow.sklearn.log_model(
        model,
        "model",
        skops_trusted_types=["sklearn.tree._tree.Tree"]
    )

    print(f"MAE : {mae:.2f} | R² : {r2s:.2f}")

# --- 4. Sauvegarder le modèle pour FastAPI ---
# Sauvegarder la liste des colonnes attendues par le modèle
joblib.dump(list(feat_train.columns), "features.pkl")
joblib.dump(model, "Model.pkl")
print("Modèle sauvegardé dans Model.pkl ✅")