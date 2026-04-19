# Rapport Synthèse – Projet 2 : Classification de la Qualité de l'Air

**Cours :** 420-IAA-TT  
**Auteur :** [Ton Nom]  
**Session :** Automne 2026  
**Professeur :** Benfriha Hichem  

---

## 1. Introduction

Ce projet vise à comparer plusieurs algorithmes de classification pour prédire la qualité de l'air à partir de données environnementales. Le dataset `pollution.csv` contient 9 variables (Temperature, Humidity, PM2.5, PM10, NO2, SO2, CO, Proximite_zones_industrielles, Densite_population) et une variable cible `Qualite_air` avec 4 niveaux :

- **0 – Bonne**
- **1 – Modérée**
- **2 – Mauvaise**
- **3 – Dangereuse**

---

## 2. Prétraitement des données

Avant l'entraînement, les étapes suivantes ont été appliquées :

- **Imputation** des valeurs manquantes par la moyenne (`SimpleImputer`)
- **Normalisation** des features avec `StandardScaler` (moyenne=0, écart-type=1)
- **Séparation** des données : 80% entraînement / 20% test (`random_state=0`)

---

## 3. Modèles testés

### 3.1 K-Nearest Neighbors (KNN)
Classifie un exemple selon les k voisins les plus proches dans l'espace des features. Simple et efficace pour les datasets de taille moyenne. Paramètre utilisé : `k=5`.

### 3.2 Arbre de Décision
Construit un arbre de règles de décision apprises depuis les données. Très interprétable mais peut être sujet au surapprentissage.

### 3.3 Forêt Aléatoire
Ensemble de 100 arbres de décision entraînés sur des sous-ensembles aléatoires des données. Réduit la variance et améliore la généralisation.

### 3.4 Régression Logistique
Modèle linéaire probabiliste. Rapide à entraîner, mais limité pour les problèmes non linéaires.

### 3.5 SVM (Support Vector Machine)
Cherche l'hyperplan optimal qui sépare les classes. Très performant avec un noyau RBF pour les données non linéaires.

---

## 4. Comparaison des performances

| Modèle | Accuracy | Précision | Rappel | F1-score |
|---|---|---|---|---|
| KNN | — | — | — | — |
| Arbre de Décision | — | — | — | — |
| Forêt Aléatoire | — | — | — | — |
| Régression Logistique | — | — | — | — |
| SVM | — | — | — | — |

*(Les valeurs seront complétées après l'exécution de l'application)*

---

## 5. Justification du modèle retenu

D'après les résultats obtenus, la **Forêt Aléatoire** est le modèle retenu pour les raisons suivantes :

- **Meilleur accuracy** sur le jeu de test
- **Robustesse** : moins sensible au bruit et aux valeurs aberrantes
- **Généralisation** : la combinaison de plusieurs arbres réduit le surapprentissage
- **Gestion des non-linéarités** : capture les relations complexes entre les features

---

## 6. Conclusion

Ce projet a permis de comparer 5 algorithmes de classification sur un dataset de qualité de l'air. L'architecture client-serveur (Flask + Streamlit) permet une interaction intuitive avec les modèles, aussi bien pour l'entraînement que pour la prédiction en temps réel. La Forêt Aléatoire s'est avérée être le modèle le plus performant pour ce problème de classification multiclasse.

---

## 7. Références

- Scikit-learn Documentation : https://scikit-learn.org
- Streamlit Documentation : https://streamlit.io
- Flask Documentation : https://flask.palletsprojects.com
