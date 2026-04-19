from flask import Flask,request,jsonify
import pandas as pd
import os

from train import entrainer
from predict import predire, predire_csv

app=Flask(__name__)

@app.route('/train',methods=['GET'])
def route_train():
    resultats=entrainer()
    return jsonify(resultats)

@app.route('/predict',methods=['POST'])
def route_predict():
    data=request.get_json(force=True)
    valeurs=data.get('valeurs')
    nom_modele=data.get('modele','RegressionLogistique')
    pred=predire(valeurs,nom_modele)
    return jsonify({'prediction':pred})

@app.route('/predict_csv',methods=['POST'])
def route_predict_csv():
    if 'fichier' not in request.files:
        return jsonify({'erreur':'Aucun fichier recu'}),400
    fichier=request.files['fichier']
    nom_modele=request.form.get('modele','RegressionLogistique')
    df=pd.read_csv(fichier)
    df_result=predire_csv(df,nom_modele)
    return jsonify(df_result.to_dict(orient='records'))

@app.route('/models',methods=['GET'])
def route_models():
    dossier=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','models')
    modeles=[
        f.replace('.pkl','')
        for f in os.listdir(dossier)
        if f.endswith('.pkl') and f not in ['imputer.pkl','scaler.pkl']
    ]
    return jsonify(sorted(modeles))

if __name__=='__main__':
    app.run(debug=True,port=5000)
