"""
Prédiction de panne machine — pipeline simple en 2 étages

Étage 1 : Target = 0 (pas de panne) ou 1 (panne) ?
Étage 2 : si panne -> quel type ? (TWF, HDF, PWF, OSF, RNF)

Modèles comparés : Logistic Regression, Random Forest, XGBoost
Gestion du déséquilibre : class_weight="balanced" + SMOTE
"""

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, classification_report
from imblearn.over_sampling import SMOTE


# ============================================================
# ÉTAGE 1 : PANNE OUI / NON
# ============================================================

# 1. Chargement et nettoyage
df = pd.read_csv("predictive_maintenance.csv")
df = df.drop(columns=["UDI", "Product ID", "Failure Type"])

le_type = LabelEncoder()
df["Type"] = le_type.fit_transform(df["Type"])

X = df.drop(columns=["Target"])
y = df["Target"]

# 2. Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Standardisation
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. SMOTE (rééquilibrage des classes sur le train uniquement)
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

# 5. Les 3 modèles à comparer
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.1,
        scale_pos_weight=scale_pos_weight, random_state=42,
        eval_metric="logloss", n_jobs=-1,
    ),
}

# 6. Entraînement (sur données SMOTE) + évaluation
fitted_models = {}
scores = {}

for name, model in models.items():
    model.fit(X_train_smote, y_train_smote)
    y_pred = model.predict(X_test_scaled)
    fitted_models[name] = model
    scores[name] = f1_score(y_test, y_pred)
    print(f"{name} -> F1-score = {scores[name]:.4f}")

# 7. Sélection du meilleur modèle
best_model_name = max(scores, key=scores.get)
best_model = fitted_models[best_model_name]
print(f"\nMeilleur modèle : {best_model_name}")
print(classification_report(y_test, best_model.predict(X_test_scaled)))

# 8. Sauvegarde étage 1
joblib.dump(best_model, "best_model.joblib")
joblib.dump(scaler, "scaler.joblib")
joblib.dump(le_type, "type_encoder.joblib")


# ============================================================
# ÉTAGE 2 : QUEL TYPE DE PANNE
# ============================================================

# 9. On repart du CSV brut, on garde seulement les lignes en panne
df_full = pd.read_csv("predictive_maintenance.csv")
df_full = df_full.drop(columns=["UDI", "Product ID"])
df_full["Type"] = le_type.transform(df_full["Type"])

df_failures = df_full[df_full["Target"] == 1].copy()
df_failures = df_failures[df_failures["Failure Type"] != "No Failure"]

X_fail = df_failures.drop(columns=["Target", "Failure Type"])
y_fail = df_failures["Failure Type"]

le_failure = LabelEncoder()
y_fail_encoded = le_failure.fit_transform(y_fail)

# 10. Split train/test (peu de données -> pas de SMOTE ici, juste class_weight)
X_fail_train, X_fail_test, y_fail_train, y_fail_test = train_test_split(
    X_fail, y_fail_encoded, test_size=0.25, random_state=42
)

scaler_fail = StandardScaler()
X_fail_train_scaled = scaler_fail.fit_transform(X_fail_train)
X_fail_test_scaled = scaler_fail.transform(X_fail_test)

# 11. Entraînement du modèle multi-classe
model_failure_type = RandomForestClassifier(
    n_estimators=300, class_weight="balanced", max_depth=8,
    random_state=42, n_jobs=-1,
)
model_failure_type.fit(X_fail_train_scaled, y_fail_train)

print("\n--- Type de panne ---")
print(classification_report(
    y_fail_test, model_failure_type.predict(X_fail_test_scaled),
    target_names=le_failure.classes_, zero_division=0,
))

# 12. Sauvegarde étage 2
joblib.dump(model_failure_type, "failure_type_model.joblib")
joblib.dump(scaler_fail, "failure_type_scaler.joblib")
joblib.dump(le_failure, "failure_type_encoder.joblib")


# ============================================================
# FONCTION DE PRÉDICTION (utilisée par l'app)
# ============================================================

FAILURE_TYPE_LABELS_FR = {
    "TWF": "usure de l'outil",
    "HDF": "dissipation thermique",
    "PWF": "puissance anormale",
    "OSF": "surcharge mécanique",
    "RNF": "panne aléatoire",
}


def predict_machine_status(nouvelle_donnee: dict) -> dict:
    """
    nouvelle_donnee : dict avec "Type", "Air temperature [K]",
    "Process temperature [K]", "Rotational speed [rpm]",
    "Torque [Nm]", "Tool wear [min]"
    """
    x = pd.DataFrame([nouvelle_donnee])
    x["Type"] = le_type.transform(x["Type"])

    # Étage 1 : panne ou pas
    x_scaled = scaler.transform(x)
    est_en_panne = best_model.predict(x_scaled)[0]

    if est_en_panne == 0:
        return {"statut": "OK", "cause_probable": None}

    # Étage 2 : quelle cause
    x_scaled_fail = scaler_fail.transform(x)
    cause_code = le_failure.inverse_transform(
        model_failure_type.predict(x_scaled_fail)
    )[0]

    return {
        "statut": "ALERTE",
        "cause_probable": FAILURE_TYPE_LABELS_FR.get(cause_code, cause_code),
    }


# Test rapide
exemple = {
    "Type": "M",
    "Air temperature [K]": 302.5,
    "Process temperature [K]": 311.8,
    "Rotational speed [rpm]": 1350,
    "Torque [Nm]": 62.0,
    "Tool wear [min]": 210,
}

resultat = predict_machine_status(exemple)
if resultat["statut"] == "OK":
    print("\nStatut : OK")
else:
    print(f"\nStatut : ALERTE -> cause probable : {resultat['cause_probable']}")