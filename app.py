import warnings
warnings.filterwarnings('ignore')
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import json,requests

url='http://127.0.0.1:5000'
labels={0:'Bonne',1:'Moderee',2:'Mauvaise',3:'Dangereuse'}

def user_input():
    temperature=st.sidebar.slider('Temperature',-10.0,50.0,25.0)
    humidity=st.sidebar.slider('Humidity',0.0,100.0,50.0)
    pm25=st.sidebar.slider('PM2.5',0.0,500.0,30.0)
    pm10=st.sidebar.slider('PM10',0.0,600.0,40.0)
    no2=st.sidebar.slider('NO2',0.0,200.0,20.0)
    so2=st.sidebar.slider('SO2',0.0,100.0,5.0)
    co=st.sidebar.slider('CO',0.0,50.0,1.0)
    proximite=st.sidebar.slider('Proximite_zones_industrielles',0.0,10.0,3.0)
    densite=st.sidebar.slider('Densite_population',0.0,1000.0,200.0)
    data={
        'Temperature':temperature,
        'Humidity':humidity,
        'PM2.5':pm25,
        'PM10':pm10,
        'NO2':no2,
        'SO2':so2,
        'CO':co,
        'Proximite_zones_industrielles':proximite,
        'Densite_population':densite
    }
    return data

def main():
    st.set_page_config(page_title="Qualite de l'air",page_icon=':wind_face:')
    st.title(":green[Prediction de la Qualite de l'air :wind_face:]")
    st.write("""
    # :blue[Projet IA - Classification]
    ## Application de prediction de la qualite de l'air
    """)

    st.sidebar.title("Qualite de l'air")
    menu=st.sidebar.selectbox('Navigation',['Accueil','Apprentissage et comparaison','Prediction','Backend'])

    # ══ ACCUEIL ══════════════════════════════════════════════════════════════
    if menu=='Accueil':
        st.header('Presentation du projet')
        st.write('Cette application compare plusieurs modeles de classification pour predire la qualite de l\'air.')
        st.write('**Architecture :** Backend Flask + Frontend Streamlit')

        st.subheader('Niveaux de qualite :')
        st.write('- 0 : Bonne')
        st.write('- 1 : Moderee')
        st.write('- 2 : Mauvaise')
        st.write('- 3 : Dangereuse')

        st.subheader('Charger le dataset :')
        fichier=st.file_uploader('Charger pollution.csv',type=['csv'])
        if fichier is not None:
            data=pd.read_csv(fichier)
            st.write(f'Dimensions : {data.shape[0]} lignes x {data.shape[1]} colonnes')
            st.dataframe(data.head())

    # ══ APPRENTISSAGE ════════════════════════════════════════════════════════
    elif menu=='Apprentissage et comparaison':
        st.header('Apprentissage et comparaison des modeles')

        if st.button('Entrainer les modeles'):
            rep=requests.get(f'{url}/train')
            resultats=rep.json()
            st.success('Entrainement termine !')

            # Tableau
            st.subheader('Resultats des modeles :')
            lignes=[]
            for nom,stats in resultats.items():
                lignes.append({
                    'Modele':nom,
                    'Accuracy':stats['accuracy'],
                    'Precision':stats['precision'],
                    'Rappel':stats['recall'],
                    'F1-score':stats['f1_score']
                })
            df_scores=pd.DataFrame(lignes)
            df_scores=df_scores.set_index('Modele')
            st.dataframe(df_scores)

            # Graphique
            noms=list(resultats.keys())
            accuracy=[resultats[n]['accuracy'] for n in noms]
            figure,ax=plt.subplots()
            ax.bar(noms,accuracy,color='steelblue')
            ax.set_title('Comparaison des modeles - Accuracy')
            ax.set_ylabel('Accuracy')
            ax.set_ylim(0,1)
            for i,v in enumerate(accuracy):
                ax.text(i,v+0.01,str(round(v,2)),ha='center')
            plt.xticks(rotation=15)
            st.pyplot(figure)

            # Matrices de confusion
            st.subheader('Matrices de confusion :')
            for nom in noms:
                st.write(f'**{nom}**')
                cm=pd.DataFrame(resultats[nom]['matrice_confusion'])
                st.dataframe(cm)

    # ══ PREDICTION ═══════════════════════════════════════════════════════════
    elif menu=='Prediction':
        st.header('Prediction en temps reel')

        try:
            rep=requests.get(f'{url}/models')
            liste_modeles=rep.json()
            if not liste_modeles:
                liste_modeles=['KNN','ArbreDecision','ForetAleatoire','RegressionLogistique','SVM']
        except:
            liste_modeles=['KNN','ArbreDecision','ForetAleatoire','RegressionLogistique','SVM']

        modele_choisi=st.selectbox('Choisir le modele :',liste_modeles)
        mode=st.radio('Mode de prediction :',['Saisie manuelle','Charger un fichier CSV'])

        if mode=='Saisie manuelle':
            st.sidebar.header('Entrer les mesures :')
            analyse=user_input()
            st.write(pd.DataFrame([analyse]))

            if st.button('Predire'):
                requete=json.dumps({'valeurs':list(analyse.values()),'modele':modele_choisi})
                rep=requests.post(f'{url}/predict',requete)
                dict_reponse=rep.json()
                pred=dict_reponse['prediction']
                label=labels.get(int(pred),str(pred))

                if pred==0:
                    st.write(f'## :green[Qualite de l\'air : {label}]')
                elif pred==1:
                    st.write(f'## :orange[Qualite de l\'air : {label}]')
                elif pred==2:
                    st.write(f'## :red[Qualite de l\'air : {label}]')
                else:
                    st.write(f'## :red[Qualite de l\'air : {label}] :skull:')

        else:
            fichier=st.file_uploader('Charger un fichier CSV :',type=['csv'])
            if fichier is not None:
                df=pd.read_csv(fichier)
                st.subheader('Apercu des donnees :')
                st.dataframe(df.head())

                if st.button('Predire le fichier'):
                    fichier.seek(0)
                    rep=requests.post(f'{url}/predict_csv',files={'fichier':fichier},data={'modele':modele_choisi})
                    data_rep=rep.json()
                    if isinstance(data_rep,dict) and 'erreur' in data_rep:
                        st.error(f"Erreur : {data_rep['erreur']}")
                    else:
                        df_result=pd.DataFrame(data_rep)
                        st.subheader('Resultats des predictions :')
                        st.dataframe(df_result)
                        csv=df_result.to_csv(index=False).encode('utf-8')
                        st.download_button('Telecharger les resultats',csv,'predictions.csv','text/csv')

    # ══ BACKEND ══════════════════════════════════════════════════════════════
    elif menu=='Backend':
        st.header('Backend Flask - Routes disponibles :')
        st.code('/train       → GET  : Entrainer les modeles')
        st.code('/predict     → POST : Prediction (JSON)')
        st.code('/predict_csv → POST : Prediction sur fichier CSV')
        st.code('/models      → GET  : Liste des modeles disponibles')

        if st.button('Lister les modeles disponibles'):
            rep=requests.get(f'{url}/models')
            st.json(rep.json())

if __name__=='__main__':
    main()
