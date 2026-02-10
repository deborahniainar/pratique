# Projet California Housing - Régression Linéaire

Ce projet implémente un modèle de régression linéaire pour prédire le prix médian des logements en Californie, basé sur diverses caractéristiques (revenu, âge du logement, nombre de pièces, etc.).

## Prérequis

Avoir Python installé. Ce projet utilise les bibliothèques suivantes :
- **pandas** : manipulation des données
- **numpy** : calculs numériques
- **matplotlib** & **seaborn** : visualisation graphique
- **scikit-learn** (sklearn) : modélisation et Machine Learning

### Installation
Installer toutes les dépendances avec la commande suivante :

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Démarrage du projet

Pour lancer l'analyse complète (chargement des données, nettoyage, graphiques, entraînement et prédictions), exécutez simplement le script principal :

```bash
python projet_housing.py
```

## Résultats générés

Après exécution, le script va générer :
1. **Des graphiques (PNG)** dans le dossier courant :
   - `eda_*.png` : graphiques d'analyse exploratoire.
   - `resultats_*.png` : graphiques d'évaluation du modèle.
2. **Un fichier CSV** :
   - `resultats_regression.csv` : contient les prédictions et les erreurs pour l'ensemble de test.

---
*Projet réalisé à partir des instructions du fichier pratique.ipynb-Colab.pdf*
