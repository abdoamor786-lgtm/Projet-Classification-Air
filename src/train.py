import pickle
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# Chemins
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
chemin_data=os.path.join(BASE,'data','pollution.csv')
dossier_models=os.path.join(BASE,'models')

def entrainer():
    # Chargement des donnees
    data=pd.read_csv(chemin_data)
    X=data.drop('Qualite_air',axis=1)
    y=data['Qualite_air']

    # Pretraitement
    imputer=SimpleImputer(strategy='mean')
    X=imputer.fit_transform(X)
    scaler=StandardScaler()
    X=scaler.fit_transform(X)

    # Split
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=0)

    # Modeles
    modeles={
        'KNN'                 :KNeighborsClassifier(n_neighbors=5),
        'ArbreDecision'       :DecisionTreeClassifier(random_state=0),
        'ForetAleatoire'      :RandomForestClassifier(random_state=0),
        'RegressionLogistique':LogisticRegression(max_iter=2000,random_state=0),
        'SVM'                 :SVC(kernel='rbf',random_state=0)
    }

    os.makedirs(dossier_models,exist_ok=True)
    resultats={}

    for nom,modele in modeles.items():
        print(f'Entrainement : {nom}')
        modele.fit(X_train,y_train)
        y_pred=modele.predict(X_test)

        resultats[nom]={
            'accuracy' :round(accuracy_score(y_test,y_pred),4),
            'precision':round(precision_score(y_test,y_pred,average='weighted',zero_division=0),4),
            'recall'   :round(recall_score(y_test,y_pred,average='weighted',zero_division=0),4),
            'f1_score' :round(f1_score(y_test,y_pred,average='weighted',zero_division=0),4),
            'matrice_confusion':confusion_matrix(y_test,y_pred).tolist()
        }
        pickle.dump(modele,open(os.path.join(dossier_models,f'{nom}.pkl'),'wb'))

    pickle.dump(imputer,open(os.path.join(dossier_models,'imputer.pkl'),'wb'))
    pickle.dump(scaler,open(os.path.join(dossier_models,'scaler.pkl'),'wb'))
    print('Entrainement termine !')
    return resultats
