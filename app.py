import pandas as pd
from sklearn.model_selection import train_test_split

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

l_train, l_test, f_train, f_test = train_test_split(label, feats, test_size=0.2, random_state=40)

print("Forme de L_train", l_train.shape)
print("Forme de L_Teste", l_test.shape)
print("Collone utilisee", list(feats))