
import utils.session
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# --- 1. Chargement et inspection des données ---

# Configuration graphique
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

print("--- Bibliothèques importées avec succès ---")

# Chargement du jeu de données California Housing
housing = fetch_california_housing(as_frame=True)
df = housing.frame

print(f"\nDimensions du dataset : {df.shape[0]} lignes × {df.shape[1]} colonnes")
print(f"Variable cible : MedHouseVal (valeur médiane du logement en centaines de milliers de $)")

print(f"\nDescription des variables :")
print("-" * 60)
descriptions = {
    'MedInc': 'Revenu médian du quartier',
    'HouseAge': 'Âge médian des logements',
    'AveRooms': 'Nombre moyen de pièces par logement',
    'AveBedrms': 'Nombre moyen de chambres par logement',
    'Population': 'Population du quartier',
    'AveOccup': 'Nombre moyen d\'occupants par logement',
    'Latitude': 'Latitude géographique',
    'Longitude': 'Longitude géographique',
    'MedHouseVal': 'Prix médian du logement (cible)'
}
for col, desc in descriptions.items():
    print(f"  {col:15s} → {desc}")

# Afficher les premières lignes avec .head()
print("\n--- Aperçu des 5 premières lignes ---")
print(df.head())

# Utiliser .info() pour vérifier les types de colonnes et détecter les éventuelles valeurs manquantes
print("\n--- Informations sur le dataset ---")
print(df.info())

# Utiliser .describe() pour obtenir les statistiques descriptives
print("\n--- Statistiques descriptives ---")
print(df.describe())


# --- 2. Nettoyage des données ---

print("\n--- Vérification des valeurs manquantes ---")
print(df.isnull().sum())
# Si présentes, on devrait les traiter (dropna ou fillna). Ici, le dataset est propre.

print("\n--- Vérification des doublons ---")
doublons = df.duplicated().sum()
print(f"Nombre de doublons : {doublons}")
if doublons > 0:
    df = df.drop_duplicates()
    print("Doublons supprimés.")

# Détection et traitement des valeurs aberrantes (Outliers)
# On fixe des seuils raisonnables pour AveRooms et AveOccup comme suggéré
print("\n--- Filtration des outliers ---")
print("Avant filtrage :", df.shape)
df_clean = df[
    (df['AveRooms'] < 50) & 
    (df['AveOccup'] < 20) & 
    (df['AveBedrms'] < 10)  # Ajout raisonnable pour éviter des ratios aberrants
]
print("Après filtrage :", df_clean.shape)

# On travaille maintenant sur df_clean
df = df_clean.copy()


# --- 3. Analyse exploratoire (EDA) ---
print("\n--- Génération des graphiques exploratoires ---")

# a) Distribution de la variable cible
plt.figure(figsize=(10, 6))
sns.histplot(df['MedHouseVal'], kde=True, bins=50)
plt.title("Distribution du prix médian des logements (MedHouseVal)")
plt.xlabel("MedHouseVal ($100k)")
plt.ylabel("Fréquence")
plt.savefig("eda_distribution_target.png")
print("Graphique sauvegardé : eda_distribution_target.png")

# b) Matrice de corrélation
plt.figure(figsize=(12, 10))
corr_matrix = df.corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title("Matrice de corrélation")
plt.savefig("eda_correlation_matrix.png")
print("Graphique sauvegardé : eda_correlation_matrix.png")

# c) Scatter plot : MedInc vs MedHouseVal (corrélation forte attendue)
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='MedInc', y='MedHouseVal', alpha=0.5)
plt.title("Revenu médian vs Prix médian des logements")
plt.xlabel("Revenu médian (MedInc)")
plt.ylabel("Prix médian (MedHouseVal)")
plt.savefig("eda_scatter_medinc.png")
print("Graphique sauvegardé : eda_scatter_medinc.png")

# d) Carte géographique (Latitude/Longitude)
plt.figure(figsize=(10, 8))
plt.scatter(
    df['Longitude'], df['Latitude'], 
    c=df['MedHouseVal'], cmap='jet', alpha=0.4, s=df['Population']/100, label='Population'
)
plt.colorbar(label='Prix médian (MedHouseVal)')
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Prix médians des logements en Californie")
plt.legend()
plt.savefig("eda_map.png")
print("Graphique sauvegardé : eda_map.png")
plt.close('all') # Fermer les figures pour libérer mémoire


# --- 4. Ingénierie des variables (Feature Engineering) ---

print("\n--- Création de nouvelles variables ---")
# Création de variables dérivées pertinentes
df['PiecesParChambre'] = df['AveRooms'] / df['AveBedrms']
df['PopParLogement'] = df['Population'] / df['AveOccup']

# Aperçu après ajout
print(df[['PiecesParChambre', 'PopParLogement']].head())

# Séparation des features (X) et de la cible (y)
X = df.drop(columns=['MedHouseVal'])
y = df['MedHouseVal']

print(f"\nDimensions finales X : {X.shape}, y : {y.shape}")


# --- 5. Séparation entraînement / test ---
print("\n--- Séparation des données (80% entrainement, 20% test) ---")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"X_train : {X_train.shape}, X_test : {X_test.shape}")


# --- 6. Construction et entraînement du modèle ---
print("\n--- Entraînement du modèle de Régression Linéaire ---")
model = LinearRegression()
model.fit(X_train, y_train)

# Affichage des coefficients
print(f"Ordonnée à l'origine (Intercept) : {model.intercept_:.4f}")
print("\nCoefficients :")
coef_df = pd.DataFrame({'Variable': X.columns, 'Coefficient': model.coef_})
coef_df = coef_df.sort_values(by='Coefficient', ascending=False)
print(coef_df)


# --- 7. Prédiction et évaluation ---
print("\n--- Évaluation du modèle sur l'ensemble de test ---")
y_pred = model.predict(X_test)

# Calcul des métriques
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MSE  (Erreur Quadratique Moyenne) : {mse:.4f}")
print(f"RMSE (Racine Carrée de l'EQM)     : {rmse:.4f}")
print(f"MAE  (Erreur Absolue Moyenne)     : {mae:.4f}")
print(f"R²   (Coefficient de Détermination): {r2:.4f}")

if r2 > 0.6:
    print("-> Le modèle a une performance acceptable.")
else:
    print("-> Le modèle pourrait être amélioré.")


# --- 8. Visualisation des résultats ---
print("\n--- Génération des graphiques de résultats ---")

# a) Valeurs réelles vs prédites
plt.figure(figsize=(8, 8))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title("Valeurs Réelles vs Prédites")
plt.xlabel("Réel (MedHouseVal)")
plt.ylabel("Prédit (MedHouseVal)")
plt.savefig("resultats_reels_vs_predits.png")
print("Graphique sauvegardé : resultats_reels_vs_predits.png")

# b) Analyse des résidus
residus = y_test - y_pred
plt.figure(figsize=(10, 6))
sns.histplot(residus, kde=True, bins=50)
plt.title("Distribution des résidus (Erreurs)")
plt.xlabel("Résidu (Réel - Prédit)")
plt.axvline(x=0, color='r', linestyle='--')
plt.savefig("resultats_residus.png")
print("Graphique sauvegardé : resultats_residus.png")

# c) Importance des variables (Coefficients)
plt.figure(figsize=(10, 6))
sns.barplot(x='Coefficient', y='Variable', data=coef_df, palette='viridis', hue='Variable', legend=False)
plt.title("Importance des variables (Coefficients)")
plt.savefig("resultats_coefficients.png")
print("Graphique sauvegardé : resultats_coefficients.png")
plt.close('all')


# --- 9. Export des résultats ---
print("\n--- Export des résultats ---")
resultats = pd.DataFrame({
    'Features_Index': X_test.index,
    'Prix_Reel': y_test,
    'Prix_Predit': y_pred,
    'Residu': residus,
    'Erreur_Absolue': np.abs(residus)
})
# On peut ajouter les features aussi si on veut, mais c'est lourd.

file_name = "resultats_regression.csv"
resultats.to_csv(file_name, index=False)
print(f"Fichier exporté : {file_name}")
print(resultats.head())


# --- 10. Conclusion ---
print("\n--- Fin du projet ---")
print("L'ensemble des étapes a été réalisé avec succès.")
print("Vous pouvez consulter les fichiers PNG pour les graphiques et le fichier CSV pour les prédictions détaillées.")
