"""
API FastAPI pour la maintenance prédictive.

Ce script charge les modèles déjà entraînés ( .joblib) et expose
une route pour prédire si une machine va tomber en panne, et si oui,
quel type de panne est probable.

Fichiers nécessaires dans le même dossier :
    # Étage 1 : panne oui / non
    best_model.joblib            -> le modèle entraîné (Random Forest, etc.)
    scaler.joblib                 -> le StandardScaler utilisé à l'entraînement
    type_encoder.joblib           -> le LabelEncoder pour la colonne "Type"

    # Étage 2 : type de panne (TWF, HDF, PWF, OSF, RNF)
    failure_type_model.joblib     -> le modèle multi-classe (Random Forest)
    failure_type_scaler.joblib    -> le StandardScaler de l'étage 2
    failure_type_encoder.joblib   -> le LabelEncoder des types de panne
"""

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware

# 1. CHARGEMENT DES MODÈLES ET OUTILS AU DÉMARRAGE

# On charge tout une seule fois, quand le serveur démarre.
# Comme ça, chaque requête réutilise directement les modèles déjà en
# mémoire au lieu de les relire depuis le disque à chaque fois.

# --- Étage 1 : panne oui / non ---
model = joblib.load("best_model.joblib")
scaler = joblib.load("scaler.joblib")
type_encoder = joblib.load("type_encoder.joblib")

# Seuil de décision : 0.5 .
threshold = 0.5

# --- Étage 2 : type de panne ---
model_failure_type = joblib.load("failure_type_model.joblib")
scaler_fail = joblib.load("failure_type_scaler.joblib")
failure_encoder = joblib.load("failure_type_encoder.joblib")

# Libellés lisibles pour les codes de panne renvoyés par le modèle étage 2
FAILURE_TYPE_LABELS_FR = {
    "TWF": "usure de l'outil",
    "HDF": "dissipation thermique",
    "PWF": "puissance anormale",
    "OSF": "surcharge mécanique",
    "RNF": "panne aléatoire",
}

print(f"Modèle étage 1 chargé : {type(model).__name__}")
print(f"Modèle étage 2 chargé : {type(model_failure_type).__name__}")
print(f"Seuil de décision utilisé : {threshold}")


# ============================================================
# 2. FORMAT DES DONNÉES ATTENDUES EN ENTRÉE
# ============================================================
# Pydantic vérifie automatiquement que les données envoyées par l'utilisateur
# sont valides (bon type, bonnes valeurs) AVANT même d'arriver dans notre code.
# Si une valeur est incorrecte, FastAPI renvoie une erreur claire tout seul.

class MachineData(BaseModel):
    Type: str = Field(..., description="Qualité du produit : 'L', 'M' ou 'H'")
    air_temperature: float = Field(..., gt=0, description="Température de l'air (K)")
    process_temperature: float = Field(..., gt=0, description="Température du process (K)")
    rotational_speed: float = Field(..., gt=0, description="Vitesse de rotation (rpm)")
    torque: float = Field(..., ge=0, description="Couple (Nm)")
    tool_wear: float = Field(..., ge=0, description="Usure de l'outil (min)")


# ============================================================
# 3. CRÉATION DE L'APPLICATION FASTAPI
# ============================================================

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # your Vite dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# ============================================================
# 4. ROUTE DE TEST (vérifier que l'API tourne)
# ============================================================
@app.get("/")
def accueil():
    return {"message": "API de maintenance prédictive en ligne. Va sur /docs pour tester."}


# ============================================================
# 5. FONCTION UTILITAIRE : construire le DataFrame à partir de la requête
# ============================================================
def _construire_donnees(machine: MachineData) -> pd.DataFrame:
    """Construit un DataFrame avec les colonnes dans le même ordre
    qu'à l'entraînement, à partir des données reçues par l'API."""
    return pd.DataFrame([{
        "Type": machine.Type,
        "Air temperature [K]": machine.air_temperature,
        "Process temperature [K]": machine.process_temperature,
        "Rotational speed [rpm]": machine.rotational_speed,
        "Torque [Nm]": machine.torque,
        "Tool wear [min]": machine.tool_wear,
    }])


# ============================================================
# 6. ROUTE DE PRÉDICTION
# ============================================================
@app.post("/predict")
def predict(machine: MachineData):
    """
    Reçoit les mesures d'une machine et renvoie une prédiction en 2 étages :
      - Étage 1 : panne prévue ou non (0 / 1)
      - Étage 2 : si panne, quel type est le plus probable (TWF, HDF, PWF, OSF, RNF)
    """

    # --- Étape 1 : transformer les données reçues en tableau (DataFrame) ---
    # On doit respecter EXACTEMENT le même ordre de colonnes qu'à l'entraînement.
    donnees = _construire_donnees(machine)

    # --- Étape 2 : encoder la colonne "Type" (texte -> nombre) ---
    # Le modèle ne comprend pas "L"/"M"/"H" directement, il faut les convertir
    # avec le même encodeur utilisé pendant l'entraînement.
    try:
        donnees["Type"] = type_encoder.transform(donnees["Type"])
    except ValueError:
        # Si l'utilisateur envoie une lettre qui n'existe pas (ex: "X")
        valeurs_valides = list(type_encoder.classes_)
        raise HTTPException(
            status_code=422,
            detail=f"Type invalide. Valeurs acceptées : {valeurs_valides}"
        )

    # --- Étape 3 : standardiser les données (même transformation qu'à l'entraînement) ---
    donnees_standardisees = scaler.transform(donnees)

    # --- Étape 4 : demander au modèle la probabilité de panne (étage 1) ---
    probabilites = model.predict_proba(donnees_standardisees)[0]
    proba_pas_panne = probabilites[0]
    proba_panne = probabilites[1]

    # --- Étape 5 : appliquer le seuil de décision optimisé ---
    # Au lieu du seuil par défaut (0.5), on utilise celui trouvé pendant
    # l'entraînement, plus adapté car les pannes sont rares.
    prediction = 1 if proba_panne >= threshold else 0

    reponse = {
        "prediction": prediction,
        "resultat": "Panne" if prediction == 1 else "Pas de panne",
        "probabilite_panne": round(float(proba_panne), 4),
        "probabilite_pas_panne": round(float(proba_pas_panne), 4),
        "seuil_utilise": threshold,
        "type_panne_probable": None,
        "type_panne_code": None,
        "probabilites_type_panne": None,
    }

    # --- Étape 6 : si panne prévue, déterminer le type le plus probable (étage 2) ---
    if prediction == 1:
        donnees_standardisees_fail = scaler_fail.transform(donnees)

        proba_types = model_failure_type.predict_proba(donnees_standardisees_fail)[0]
        code_panne = failure_encoder.inverse_transform(
            model_failure_type.predict(donnees_standardisees_fail)
        )[0]

        reponse["type_panne_code"] = code_panne
        reponse["type_panne_probable"] = FAILURE_TYPE_LABELS_FR.get(code_panne, code_panne)
        reponse["probabilites_type_panne"] = {
            classe: round(float(proba), 4)
            for classe, proba in zip(failure_encoder.classes_, proba_types)
        }

    return reponse