# Projet IA – Classification de la Qualité de l'Air

**Cours :** 420-IAA-TT  
**Auteur :** [Ton Nom]  
**Session :** Automne 2026  
**Professeur :** Benfriha Hichem  

---

## Description

Application client-serveur permettant de comparer plusieurs algorithmes de classification pour prédire le niveau de qualité de l'air (**Bonne, Modérée, Mauvaise, Dangereuse**) à partir de mesures environnementales (PM2.5, NO₂, SO₂, CO, etc.).

---

## Architecture

```
ProjetStyle/
├── app.py              ← Frontend Streamlit (client)
├── requirements.txt    ← Dépendances Python
├── data/
│   └── pollution.csv   ← Dataset
├── models/             ← Modèles sauvegardés (.pkl)
└── src/
    ├── serveur.py      ← Backend Flask (serveur)
    ├── train.py        ← Entraînement des modèles
    └── predict.py      ← Prédiction
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Étapes d'exécution

### 1. Lancer le serveur Flask (Terminal 1)
```bash
cd src
python serveur.py
```
Le serveur démarre sur : `http://127.0.0.1:5000`

### 2. Lancer l'interface Streamlit (Terminal 2)
```bash
streamlit run app.py
```
L'application s'ouvre sur : `http://localhost:8501`

### 3. Utilisation
1. Aller dans **"Apprentissage et comparaison"**
2. Cliquer sur **"Entraîner les modèles"**
3. Consulter les résultats (tableau + graphique + matrices de confusion)
4. Aller dans **"Prédiction"** pour tester un modèle

---

## API REST – Routes disponibles

| Méthode | Route | Description |
|---|---|---|
| GET | `/train` | Entraîne tous les modèles et retourne les métriques |
| POST | `/predict` | Prédit la qualité pour un vecteur JSON |
| POST | `/predict_csv` | Prédit sur un fichier CSV entier |
| GET | `/models` | Liste les modèles disponibles |

### Exemple d'appel `/predict`
```json
POST http://127.0.0.1:5000/predict
{
    "valeurs": [25.0, 50.0, 30.0, 40.0, 20.0, 5.0, 1.0, 3.0, 200.0],
    "modele": "ForetAleatoire"
}
```

### Réponse
```json
{
    "prediction": 0
}
```

---

## Modèles utilisés

| Modèle | Paramètres |
|---|---|
| KNN | k=5 |
| Arbre de décision | random_state=0 |
| Forêt aléatoire | random_state=0 |
| Régression logistique | max_iter=2000 |
| SVM | kernel=rbf |

---

## Métriques évaluées

- Accuracy
- Précision (weighted)
- Rappel (weighted)
- F1-score (weighted)
- Matrice de confusion

---

## Dataset

- **Fichier :** `pollution.csv`
- **Cible :** `Qualite_air` (0=Bonne, 1=Modérée, 2=Mauvaise, 3=Dangereuse)
- **Features :** Temperature, Humidity, PM2.5, PM10, NO2, SO2, CO, Proximite_zones_industrielles, Densite_population
