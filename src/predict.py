import pickle
import numpy as np
import pandas as pd
import os

# Chargement des artefacts (comme le prof charge son modele au niveau du module)
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dossier_models=os.path.join(BASE,'models')

labels={0:'Bonne',1:'Moderee',2:'Mauvaise',3:'Dangereuse'}

def predire(valeurs,nom_modele='RegressionLogistique'):
    modele=pickle.load(open(os.path.join(dossier_models,f'{nom_modele}.pkl'),'rb'))
    imputer=pickle.load(open(os.path.join(dossier_models,'imputer.pkl'),'rb'))
    scaler=pickle.load(open(os.path.join(dossier_models,'scaler.pkl'),'rb'))

    data=np.array(valeurs).reshape(1,-1)
    data=imputer.transform(data)
    data=scaler.transform(data)

    pred=modele.predict(data)
    return int(pred[0])


def predire_csv(df,nom_modele='RegressionLogistique'):
    modele=pickle.load(open(os.path.join(dossier_models,f'{nom_modele}.pkl'),'rb'))
    imputer=pickle.load(open(os.path.join(dossier_models,'imputer.pkl'),'rb'))
    scaler=pickle.load(open(os.path.join(dossier_models,'scaler.pkl'),'rb'))

    # Supprimer la colonne cible si presente
    df_features=df.drop(columns=['Qualite_air'],errors='ignore')

    X=imputer.transform(df_features.values)
    X=scaler.transform(X)

    predictions=modele.predict(X)
    df_result=df_features.copy()
    df_result['Prediction']=predictions
    df_result['Label']=df_result['Prediction'].apply(lambda x:labels.get(int(x),str(x)))
    return df_result
