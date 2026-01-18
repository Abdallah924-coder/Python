import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import io
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Analyseur de Données en Ligne",
    page_icon="📊",
    layout="wide"
)

# Titre de l'application
st.title("📊 Analyseur de Données en Ligne")
st.markdown("""
    ### Téléchargez vos données et obtenez instantanément des analyses et visualisations
    *Supporte les formats : CSV, Excel (xls, xlsx), JSON*
""")

# Sidebar pour les options
with st.sidebar:
    st.header("⚙️ Paramètres")
    st.markdown("---")
    
    # Options d'analyse
    st.subheader("Options d'analyse")
    show_descriptive = st.checkbox("Statistiques descriptives", value=True)
    show_missing = st.checkbox("Valeurs manquantes", value=True)
    show_correlation = st.checkbox("Matrice de corrélation", value=True)
    
    # Options de visualisation
    st.subheader("Options de visualisation")
    hist_bins = st.slider("Nombre de bins pour histogrammes", 10, 100, 30)
    chart_theme = st.selectbox("Thème des graphiques", 
                              ["plotly", "seaborn", "ggplot2", "simple_white"])
    
    st.markdown("---")
    st.info("""
        **Instructions :**
        1. Téléchargez votre fichier
        2. Configurez les options
        3. Explorez vos données
    """)

# Zone de téléchargement de fichier
uploaded_file = st.file_uploader(
    "📁 Téléchargez votre fichier de données",
    type=['csv', 'xlsx', 'xls', 'json'],
    help="Formats supportés : CSV, Excel, JSON"
)

if uploaded_file is not None:
    # Charger les données
    try:
        file_extension = uploaded_file.name.split('.')[-1].lower()
        
        if file_extension == 'csv':
            df = pd.read_csv(uploaded_file)
        elif file_extension in ['xls', 'xlsx']:
            df = pd.read_excel(uploaded_file)
        elif file_extension == 'json':
            df = pd.read_json(uploaded_file)
        else:
            st.error("Format de fichier non supporté")
            st.stop()
        
        st.success(f"✅ Données chargées avec succès ! ({df.shape[0]} lignes, {df.shape[1]} colonnes)")
        
        # Onglets pour l'analyse
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📋 Aperçu", "📈 Statistiques", "📊 Visualisations", "🔍 Corrélations", "💾 Export"
        ])
        
        with tab1:
            st.header("Aperçu des Données")
            
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Prévisualisation")
                preview_rows = st.slider("Nombre de lignes à afficher", 5, 50, 10)
                st.dataframe(df.head(preview_rows), use_container_width=True)
            
            with col2:
                st.subheader("Informations sur les données")
                buffer = io.StringIO()
                df.info(buf=buffer)
                info_text = buffer.getvalue()
                
                # Afficher les informations de manière formatée
                st.text("Types de données :")
                dtypes_df = pd.DataFrame(df.dtypes, columns=['Type'])
                st.dataframe(dtypes_df, use_container_width=True)
                
                st.metric("Lignes", df.shape[0])
                st.metric("Colonnes", df.shape[1])
                st.metric("Cellules", df.shape[0] * df.shape[1])
                
                # Valeurs manquantes
                missing_values = df.isnull().sum().sum()
                st.metric("Valeurs manquantes", missing_values)
        
        with tab2:
            st.header("Analyse Statistique")
            
            if show_descriptive:
                st.subheader("📊 Statistiques Descriptives")
                st.dataframe(df.describe(), use_container_width=True)
            
            if show_missing:
                st.subheader("⚠️ Valeurs Manquantes")
                missing_data = df.isnull().sum()
                missing_percent = (missing_data / len(df)) * 100
                missing_df = pd.DataFrame({
                    'Valeurs manquantes': missing_data,
                    'Pourcentage (%)': missing_percent.round(2)
                })
                missing_df = missing_df[missing_df['Valeurs manquantes'] > 0]
                
                if len(missing_df) > 0:
                    st.dataframe(missing_df, use_container_width=True)
                    
                    # Graphique des valeurs manquantes
                    fig_missing = go.Figure(data=[
                        go.Bar(x=missing_df.index, y=missing_df['Pourcentage (%)'],
                              marker_color='coral')
                    ])
                    fig_missing.update_layout(
                        title='Pourcentage de valeurs manquantes par colonne',
                        xaxis_title='Colonne',
                        yaxis_title='Pourcentage (%)'
                    )
                    st.plotly_chart(fig_missing, use_container_width=True)
                else:
                    st.success("🎉 Aucune valeur manquante trouvée !")
            
            # Analyse par type de colonne
            st.subheader("🔎 Analyse par Type de Données")
            
            # Colonnes numériques
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                st.write(f"**Colonnes numériques ({len(numeric_cols)})**: {', '.join(numeric_cols)}")
            
            # Colonnes catégorielles
            categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
            if categorical_cols:
                st.write(f"**Colonnes catégorielles ({len(categorical_cols)})**: {', '.join(categorical_cols)}")
        
        with tab3:
            st.header("📊 Visualisations")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Histogrammes")
                if numeric_cols:
                    selected_numeric = st.selectbox("Choisissez une colonne numérique", numeric_cols)
                    
                    fig_hist = px.histogram(df, x=selected_numeric,
                                           nbins=hist_bins,
                                           title=f'Distribution de {selected_numeric}',
                                           template=chart_theme)
                    fig_hist.update_layout(bargap=0.1)
                    st.plotly_chart(fig_hist, use_container_width=True)
                else:
                    st.warning("Aucune colonne numérique disponible pour l'histogramme")
            
            with col2:
                st.subheader("Boîtes à Moustaches")
                if numeric_cols:
                    selected_boxplot = st.selectbox("Choisissez une colonne pour la boîte à moustaches", 
                                                   numeric_cols, key='boxplot')
                    
                    fig_box = px.box(df, y=selected_boxplot,
                                    title=f'Boîte à moustaches de {selected_boxplot}',
                                    template=chart_theme)
                    st.plotly_chart(fig_box, use_container_width=True)
                else:
                    st.warning("Aucune colonne numérique disponible pour la boîte à moustaches")
            
            # Graphiques pour données catégorielles
            if categorical_cols:
                st.subheader("Données Catégorielles")
                
                selected_cat = st.selectbox("Choisissez une colonne catégorielle", categorical_cols)
                
                if df[selected_cat].nunique() <= 20:
                    value_counts = df[selected_cat].value_counts().reset_index()
                    value_counts.columns = [selected_cat, 'Count']
                    
                    fig_bar = px.bar(value_counts, 
                                    x=selected_cat, 
                                    y='Count',
                                    title=f'Distribution de {selected_cat}',
                                    color='Count',
                                    color_continuous_scale='Viridis',
                                    template=chart_theme)
                    st.plotly_chart(fig_bar, use_container_width=True)
                    
                    # Camembert pour catégories limitées
                    if df[selected_cat].nunique() <= 8:
                        fig_pie = px.pie(value_counts,
                                        names=selected_cat,
                                        values='Count',
                                        title=f'Répartition de {selected_cat}',
                                        template=chart_theme)
                        st.plotly_chart(fig_pie, use_container_width=True)
        
        with tab4:
            st.header("🔗 Analyse des Corrélations")
            
            if len(numeric_cols) >= 2:
                if show_correlation:
                    # Matrice de corrélation
                    corr_matrix = df[numeric_cols].corr()
                    
                    fig_corr = go.Figure(data=go.Heatmap(
                        z=corr_matrix.values,
                        x=corr_matrix.columns,
                        y=corr_matrix.columns,
                        colorscale='RdBu',
                        zmid=0,
                        text=corr_matrix.round(2).values,
                        texttemplate='%{text}',
                        textfont={"size": 10}
                    ))
                    
                    fig_corr.update_layout(
                        title='Matrice de Corrélation',
                        width=800,
                        height=600,
                        xaxis_showgrid=False,
                        yaxis_showgrid=False,
                        yaxis_autorange='reversed',
                        template=chart_theme
                    )
                    
                    st.plotly_chart(fig_corr, use_container_width=True)
                    
                    # Top des corrélations
                    st.subheader("Top des Corrélations")
                    corr_pairs = []
                    for i in range(len(numeric_cols)):
                        for j in range(i+1, len(numeric_cols)):
                            col1, col2 = numeric_cols[i], numeric_cols[j]
                            corr = corr_matrix.loc[col1, col2]
                            if not pd.isna(corr):
                                corr_pairs.append((col1, col2, corr))
                    
                    corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
                    
                    # Afficher les top 10
                    corr_df = pd.DataFrame(corr_pairs[:10], 
                                          columns=['Variable 1', 'Variable 2', 'Corrélation'])
                    st.dataframe(corr_df.style.background_gradient(
                        subset=['Corrélation'], 
                        cmap='RdYlBu', 
                        vmin=-1, 
                        vmax=1
                    ), use_container_width=True)
                    
                    # Nuage de points pour la meilleure corrélation
                    if corr_pairs:
                        st.subheader("Meilleure Corrélation - Nuage de Points")
                        best_col1, best_col2, best_corr = corr_pairs[0]
                        
                        fig_scatter = px.scatter(df,
                                                x=best_col1,
                                                y=best_col2,
                                                title=f'{best_col1} vs {best_col2} (corr = {best_corr:.2f})',
                                                trendline='ols',
                                                template=chart_theme)
                        st.plotly_chart(fig_scatter, use_container_width=True)
                else:
                    st.info("Activez 'Matrice de corrélation' dans les paramètres pour voir cette section")
            else:
                st.warning("Au moins 2 colonnes numériques sont nécessaires pour l'analyse de corrélation")
        
        with tab5:
            st.header("💾 Export des Résultats")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Exporter les Données")
                
                # Nettoyage des données
                if st.button("🔧 Nettoyer les valeurs manquantes"):
                    df_clean = df.copy()
                    for col in numeric_cols:
                        df_clean[col].fillna(df_clean[col].median(), inplace=True)
                    for col in categorical_cols:
                        df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
                    df = df_clean
                    st.success("Données nettoyées !")
                
                # Téléchargement des données
                export_format = st.selectbox("Format d'export", ['CSV', 'Excel', 'JSON'])
                
                if export_format == 'CSV':
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Télécharger en CSV",
                        data=csv,
                        file_name=f"data_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
                elif export_format == 'Excel':
                    buffer = io.BytesIO()
                    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                        df.to_excel(writer, index=False, sheet_name='Données')
                    st.download_button(
                        label="📥 Télécharger en Excel",
                        data=buffer.getvalue(),
                        file_name=f"data_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
            
            with col2:
                st.subheader("Rapport d'Analyse")
                
                # Générer un rapport texte
                report = f"""
                RAPPORT D'ANALYSE DE DONNÉES
                Généré le: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                Source: {uploaded_file.name}
                
                SOMMAIRE:
                - Lignes: {df.shape[0]}
                - Colonnes: {df.shape[1]}
                - Valeurs manquantes: {df.isnull().sum().sum()}
                - Colonnes numériques: {len(numeric_cols)}
                - Colonnes catégorielles: {len(categorical_cols)}
                
                STATISTIQUES CLÉS:
                """
                
                if numeric_cols:
                    report += "\nMoyennes des colonnes numériques:\n"
                    for col in numeric_cols[:5]:  # Limiter aux 5 premières
                        report += f"- {col}: {df[col].mean():.2f}\n"
                
                # Télécharger le rapport
                st.download_button(
                    label="📄 Télécharger le Rapport",
                    data=report,
                    file_name=f"rapport_analyse_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain"
                )
    
    except Exception as e:
        st.error(f"❌ Erreur lors du traitement du fichier: {str(e)}")
        st.info("Assurez-vous que le fichier est bien formaté et non corrompu.")

else:
    # Page d'accueil lorsque aucun fichier n'est téléchargé
    st.markdown("""
    ## Bienvenue dans l'Analyseur de Données en Ligne !
    
    ### Comment utiliser cette application :
    
    1. **Téléchargez votre fichier** de données dans la zone ci-dessus
    2. **Explorez vos données** à travers les différents onglets
    3. **Visualisez les patterns** avec des graphiques interactifs
    4. **Exportez les résultats** pour les partager
    
    ### Fonctionnalités disponibles :
    
    📋 **Aperçu des données** - Visualisez et explorez vos données
    📈 **Statistiques** - Obtenez des statistiques descriptives détaillées
    📊 **Visualisations** - Créez des graphiques interactifs
    🔍 **Corrélations** - Découvrez les relations entre variables
    💾 **Export** - Téléchargez vos données et analyses
    
    ### Formats supportés :
    - CSV (Comma Separated Values)
    - Excel (.xls, .xlsx)
    - JSON (JavaScript Object Notation)
    
    ⚠️ **Note** : Les données sont traitées localement dans votre navigateur et ne sont pas envoyées à nos serveurs.
    """)
    
    # Exemple de données
    st.subheader("🎯 Exemple de format de données")
    example_data = pd.DataFrame({
        'Nom': ['Alice', 'Bob', 'Charlie', 'Diana'],
        'Âge': [25, 30, 35, 28],
        'Salaire': [50000, 60000, 75000, 55000],
        'Ville': ['Paris', 'Lyon', 'Paris', 'Marseille'],
        'Note': [8.5, 7.2, 9.1, 8.8]
    })
    st.dataframe(example_data, use_container_width=True)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>By WorldifyIA | 
        <a href='https://github.com/Abdallah924-coder/data-analyzer' target='_blank'>Code Source</a></p>
    </div>
    """,
    unsafe_allow_html=True
)