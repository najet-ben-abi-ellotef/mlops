
# ==========================================================
# 1. IMPORTER LES BIBLIOTHÈQUES
# ==========================================================

import shutil                  # Supprimer un dossier existant
import pandas as pd             # Lire et préparer les données
import mlflow.sklearn            # Enregistrer le modèle avec MLflow

from sklearn.ensemble import RandomForestClassifier


# ==========================================================
# 2. LIRE ET PRÉPARER LES DONNÉES
# ==========================================================

# Charger le dataset
df = pd.read_csv("churn_data.csv")

# Séparer les variables explicatives (X) et la variable cible (y)
X = pd.get_dummies(
    df.drop(columns=["churn"]),
    columns=["abonnement"]
)

y = df["churn"]


# ==========================================================
# 3. ENTRAÎNER LE MODÈLE
# ==========================================================

# Créer le modèle Random Forest
# n_estimators=100 : utiliser 100 arbres de décision
# random_state=42 : garantir la reproductibilité des résultats

modele = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Entraîner le modèle sur les données
modele.fit(X, y)


# ==========================================================
# 4. SAUVEGARDER LE MODÈLE
# ==========================================================

# Supprimer l'ancien dossier "model" s'il existe
# ignore_errors=True : ne pas générer d'erreur si le dossier n'existe pas

shutil.rmtree("model", ignore_errors=True)

# Sauvegarder le modèle dans un dossier local avec MLflow
# Aucun serveur MLflow n'est nécessaire ici

mlflow.sklearn.save_model(
    modele,
    "model",
    serialization_format="cloudpickle"
)


# ==========================================================
# 5. AFFICHER UN MESSAGE DE CONFIRMATION
# ==========================================================

print("Modèle entraîné et écrit dans le dossier model/")
