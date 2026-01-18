#!/usr/bin/env python3
"""
Script d'analyse et visualisation de données avec Pandas et Matplotlib
Auteur: [Votre nom]
Date: [Date]
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

# Configuration de l'affichage pour une meilleure lisibilité
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
plt.style.use('seaborn-v0_8-darkgrid')

class DataAnalyzer:
    """
    Classe pour l'analyse et la visualisation de données
    """
    
    def __init__(self, file_path=None, df=None):
        """
        Initialise l'analyseur avec un fichier ou un DataFrame existant
        
        Args:
            file_path (str): Chemin vers le fichier de données
            df (DataFrame): DataFrame pandas existant
        """
        if df is not None:
            self.df = df
            self.data_source = "DataFrame fourni"
        elif file_path:
            self.df = self.load_data(file_path)
            self.data_source = file_path
        else:
            self.df = None
            self.data_source = None
    
    def load_data(self, file_path):
        """
        Charge les données depuis différents formats de fichiers
        
        Args:
            file_path (str): Chemin vers le fichier
            
        Returns:
            DataFrame: Les données chargées
        """
        file_extension = os.path.splitext(file_path)[1].lower()
        
        try:
            if file_extension == '.csv':
                df = pd.read_csv(file_path)
            elif file_extension in ['.xls', '.xlsx']:
                df = pd.read_excel(file_path)
            elif file_extension == '.json':
                df = pd.read_json(file_path)
            elif file_extension == '.parquet':
                df = pd.read_parquet(file_path)
            else:
                raise ValueError(f"Format de fichier non supporté: {file_extension}")
            
            print(f"✅ Données chargées avec succès depuis {file_path}")
            print(f"   Shape: {df.shape[0]} lignes, {df.shape[1]} colonnes")
            return df
            
        except Exception as e:
            print(f"❌ Erreur lors du chargement des données: {e}")
            return None
    
    def explore_data(self):
        """
        Effectue une exploration initiale des données
        """
        if self.df is None:
            print("❌ Aucune donnée à analyser")
            return
        
        print("\n" + "="*80)
        print("EXPLORATION DES DONNÉES")
        print("="*80)
        
        # Informations de base
        print(f"\n📊 Source des données: {self.data_source}")
        print(f"📐 Dimensions: {self.df.shape[0]} lignes × {self.df.shape[1]} colonnes")
        
        # Aperçu des données
        print("\n👁️  Aperçu des données (5 premières lignes):")
        print(self.df.head())
        
        # Informations sur les colonnes
        print("\n📋 Informations sur les colonnes:")
        print(self.df.info())
        
        # Statistiques descriptives
        print("\n📈 Statistiques descriptives:")
        print(self.df.describe(include='all'))
        
        # Valeurs manquantes
        print("\n⚠️  Valeurs manquantes par colonne:")
        missing_data = self.df.isnull().sum()
        missing_percent = (missing_data / len(self.df)) * 100
        missing_df = pd.DataFrame({
            'Valeurs manquantes': missing_data,
            'Pourcentage (%)': missing_percent.round(2)
        })
        print(missing_df[missing_df['Valeurs manquantes'] > 0])
    
    def clean_data(self):
        """
        Nettoie les données en traitant les valeurs manquantes et aberrantes
        """
        if self.df is None:
            print("❌ Aucune donnée à nettoyer")
            return
        
        print("\n" + "="*80)
        print("NETTOYAGE DES DONNÉES")
        print("="*80)
        
        # 1. Traitement des valeurs manquantes
        initial_rows = len(self.df)
        
        # Option 1: Supprimer les lignes avec trop de valeurs manquantes
        threshold = 0.7  # Supprimer les colonnes avec plus de 70% de valeurs manquantes
        self.df = self.df.loc[:, self.df.isnull().mean() < threshold]
        
        # Option 2: Imputer les valeurs manquantes
        for column in self.df.select_dtypes(include=[np.number]).columns:
            if self.df[column].isnull().any():
                self.df[column].fillna(self.df[column].median(), inplace=True)
        
        for column in self.df.select_dtypes(include=['object']).columns:
            if self.df[column].isnull().any():
                self.df[column].fillna(self.df[column].mode()[0], inplace=True)
        
        # 2. Traitement des doublons
        duplicates = self.df.duplicated().sum()
        if duplicates > 0:
            self.df = self.df.drop_duplicates()
            print(f"🗑️  {duplicates} doublons supprimés")
        
        print(f"✅ Données nettoyées")
        print(f"   Avant: {initial_rows} lignes, {self.df.shape[1]} colonnes")
        print(f"   Après: {len(self.df)} lignes, {self.df.shape[1]} colonnes")
    
    def analyze_numerical_features(self):
        """
        Analyse des caractéristiques numériques
        """
        if self.df is None:
            print("❌ Aucune donnée à analyser")
            return
        
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        if not numerical_cols:
            print("⚠️  Aucune colonne numérique trouvée")
            return
        
        print("\n" + "="*80)
        print("ANALYSE DES VARIABLES NUMÉRIQUES")
        print("="*80)
        
        # Analyse de base pour chaque variable numérique
        for col in numerical_cols:
            print(f"\n📊 {col}:")
            print(f"   Min: {self.df[col].min():.2f}")
            print(f"   Max: {self.df[col].max():.2f}")
            print(f"   Moyenne: {self.df[col].mean():.2f}")
            print(f"   Médiane: {self.df[col].median():.2f}")
            print(f"   Écart-type: {self.df[col].std():.2f}")
            print(f"   Skewness: {self.df[col].skew():.2f}")
    
    def analyze_categorical_features(self):
        """
        Analyse des caractéristiques catégorielles
        """
        if self.df is None:
            print("❌ Aucune donnée à analyser")
            return
        
        categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        if not categorical_cols:
            print("⚠️  Aucune colonne catégorielle trouvée")
            return
        
        print("\n" + "="*80)
        print("ANALYSE DES VARIABLES CATÉGORIELLES")
        print("="*80)
        
        for col in categorical_cols:
            print(f"\n📊 {col}:")
            unique_values = self.df[col].nunique()
            print(f"   Valeurs uniques: {unique_values}")
            
            if unique_values <= 10:
                value_counts = self.df[col].value_counts()
                for value, count in value_counts.items():
                    percentage = (count / len(self.df)) * 100
                    print(f"   '{value}': {count} ({percentage:.1f}%)")
    
    def create_visualizations(self, output_dir='visualizations'):
        """
        Crée des visualisations des données
        
        Args:
            output_dir (str): Répertoire de sortie pour les graphiques
        """
        if self.df is None:
            print("❌ Aucune donnée à visualiser")
            return
        
        # Créer le répertoire de sortie s'il n'existe pas
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n" + "="*80)
        print("CRÉATION DES VISUALISATIONS")
        print("="*80)
        
        # 1. Distribution des variables numériques
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        if numerical_cols:
            print("\n📈 Création des histogrammes...")
            for i, col in enumerate(numerical_cols[:6]):  # Limiter à 6 colonnes
                plt.figure(figsize=(10, 6))
                plt.hist(self.df[col].dropna(), bins=30, edgecolor='black', alpha=0.7)
                plt.title(f'Distribution de {col}', fontsize=14, fontweight='bold')
                plt.xlabel(col, fontsize=12)
                plt.ylabel('Fréquence', fontsize=12)
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig(f'{output_dir}/histogram_{col}.png', dpi=150)
                plt.close()
                print(f"   ✅ Histogramme pour {col} sauvegardé")
        
        # 2. Boîtes à moustaches pour les variables numériques
        if numerical_cols:
            print("\n📦 Création des boîtes à moustaches...")
            for i, col in enumerate(numerical_cols[:6]):
                plt.figure(figsize=(10, 6))
                plt.boxplot(self.df[col].dropna())
                plt.title(f'Boîte à moustaches de {col}', fontsize=14, fontweight='bold')
                plt.ylabel(col, fontsize=12)
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig(f'{output_dir}/boxplot_{col}.png', dpi=150)
                plt.close()
                print(f"   ✅ Boîte à moustaches pour {col} sauvegardée")
        
        # 3. Diagrammes en barres pour les variables catégorielles
        categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        if categorical_cols:
            print("\n📊 Création des diagrammes en barres...")
            for i, col in enumerate(categorical_cols[:6]):
                if self.df[col].nunique() <= 15:  # Limiter aux variables avec peu de catégories
                    value_counts = self.df[col].value_counts().head(10)  # Limiter aux 10 premières
                    plt.figure(figsize=(12, 6))
                    bars = plt.bar(range(len(value_counts)), value_counts.values, 
                                 color=plt.cm.Set3(np.arange(len(value_counts))))
                    plt.title(f'Distribution de {col}', fontsize=14, fontweight='bold')
                    plt.xlabel(col, fontsize=12)
                    plt.ylabel('Fréquence', fontsize=12)
                    plt.xticks(range(len(value_counts)), value_counts.index, rotation=45, ha='right')
                    
                    # Ajouter les valeurs sur les barres
                    for bar in bars:
                        height = bar.get_height()
                        plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                                f'{int(height)}', ha='center', va='bottom')
                    
                    plt.tight_layout()
                    plt.savefig(f'{output_dir}/barchart_{col}.png', dpi=150)
                    plt.close()
                    print(f"   ✅ Diagramme en barres pour {col} sauvegardé")
        
        # 4. Matrice de corrélation (si plusieurs variables numériques)
        if len(numerical_cols) > 1:
            print("\n🔗 Création de la matrice de corrélation...")
            corr_matrix = self.df[numerical_cols].corr()
            
            plt.figure(figsize=(12, 10))
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                       square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
            plt.title('Matrice de Corrélation', fontsize=16, fontweight='bold')
            plt.tight_layout()
            plt.savefig(f'{output_dir}/correlation_matrix.png', dpi=150)
            plt.close()
            print(f"   ✅ Matrice de corrélation sauvegardée")
        
        # 5. Nuage de points pour les paires de variables corrélées
        if len(numerical_cols) >= 2:
            print("\n✨ Création des nuages de points...")
            # Trouver les paires les plus corrélées
            corr_pairs = []
            for i in range(len(numerical_cols)):
                for j in range(i+1, len(numerical_cols)):
                    col1, col2 = numerical_cols[i], numerical_cols[j]
                    corr = abs(self.df[col1].corr(self.df[col2]))
                    if corr > 0.5:  # Seuil de corrélation
                        corr_pairs.append((col1, col2, corr))
            
            # Trier par corrélation décroissante
            corr_pairs.sort(key=lambda x: x[2], reverse=True)
            
            # Créer les graphiques pour les 3 paires les plus corrélées
            for i, (col1, col2, corr) in enumerate(corr_pairs[:3]):
                plt.figure(figsize=(10, 6))
                plt.scatter(self.df[col1], self.df[col2], alpha=0.5)
                plt.title(f'{col1} vs {col2} (corr = {corr:.2f})', 
                         fontsize=14, fontweight='bold')
                plt.xlabel(col1, fontsize=12)
                plt.ylabel(col2, fontsize=12)
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig(f'{output_dir}/scatter_{col1}_{col2}.png', dpi=150)
                plt.close()
                print(f"   ✅ Nuage de points pour {col1} vs {col2} sauvegardé")
        
        print(f"\n✅ Toutes les visualisations ont été sauvegardées dans le dossier '{output_dir}/'")
    
    def save_report(self, output_file='data_analysis_report.txt'):
        """
        Génère un rapport d'analyse complet
        
        Args:
            output_file (str): Nom du fichier de sortie
        """
        if self.df is None:
            print("❌ Aucune donnée pour générer un rapport")
            return
        
        print(f"\n📝 Génération du rapport d'analyse...")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("RAPPORT D'ANALYSE DE DONNÉES\n")
            f.write("="*80 + "\n\n")
            
            f.write(f"Date de génération: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Source des données: {self.data_source}\n")
            f.write(f"Dimensions: {self.df.shape[0]} lignes × {self.df.shape[1]} colonnes\n\n")
            
            f.write("1. RÉSUMÉ DES DONNÉES\n")
            f.write("-"*40 + "\n")
            f.write(f"Colonnes: {', '.join(self.df.columns.tolist())}\n\n")
            
            f.write("2. TYPES DE DONNÉES\n")
            f.write("-"*40 + "\n")
            for col in self.df.columns:
                f.write(f"{col}: {self.df[col].dtype}\n")
            
            f.write("\n3. VALEURS MANQUANTES\n")
            f.write("-"*40 + "\n")
            missing_data = self.df.isnull().sum()
            for col, count in missing_data.items():
                if count > 0:
                    percentage = (count / len(self.df)) * 100
                    f.write(f"{col}: {count} valeurs manquantes ({percentage:.2f}%)\n")
            if missing_data.sum() == 0:
                f.write("Aucune valeur manquante\n")
            
            f.write("\n4. STATISTIQUES DESCRIPTIVES\n")
            f.write("-"*40 + "\n")
            f.write(self.df.describe(include='all').to_string())
            
            f.write("\n\n5. ANALYSE DES VARIABLES NUMÉRIQUES\n")
            f.write("-"*40 + "\n")
            numerical_cols = self.df.select_dtypes(include=[np.number]).columns
            for col in numerical_cols:
                f.write(f"\n{col}:\n")
                f.write(f"  Min: {self.df[col].min():.2f}\n")
                f.write(f"  Max: {self.df[col].max():.2f}\n")
                f.write(f"  Moyenne: {self.df[col].mean():.2f}\n")
                f.write(f"  Médiane: {self.df[col].median():.2f}\n")
                f.write(f"  Écart-type: {self.df[col].std():.2f}\n")
            
            f.write("\n\n6. ANALYSE DES VARIABLES CATÉGORIELLES\n")
            f.write("-"*40 + "\n")
            categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns
            for col in categorical_cols:
                f.write(f"\n{col}:\n")
                unique_count = self.df[col].nunique()
                f.write(f"  Nombre de valeurs uniques: {unique_count}\n")
                if unique_count <= 10:
                    for value, count in self.df[col].value_counts().items():
                        percentage = (count / len(self.df)) * 100
                        f.write(f"  '{value}': {count} ({percentage:.1f}%)\n")
        
        print(f"✅ Rapport sauvegardé dans '{output_file}'")


def example_usage():
    """
    Exemple d'utilisation de la classe DataAnalyzer
    """
    print("Exemple d'analyse de données avec des données simulées")
    
    # Créer un jeu de données d'exemple
    np.random.seed(42)
    n_samples = 1000
    
    example_data = {
        'Age': np.random.normal(35, 10, n_samples).clip(18, 70),
        'Salaire': np.random.normal(50000, 15000, n_samples).clip(20000, 120000),
        'Expérience': np.random.normal(10, 5, n_samples).clip(0, 30),
        'Genre': np.random.choice(['Homme', 'Femme', 'Autre'], n_samples, p=[0.48, 0.48, 0.04]),
        'Ville': np.random.choice(['Paris', 'Lyon', 'Marseille', 'Toulouse', 'Bordeaux'], n_samples),
        'Satisfaction': np.random.randint(1, 11, n_samples),
        'Département': np.random.choice(['IT', 'RH', 'Marketing', 'Ventes', 'Finance'], n_samples)
    }
    
    df_example = pd.DataFrame(example_data)
    
    # Ajouter quelques valeurs manquantes pour l'exemple
    for col in ['Age', 'Salaire']:
        df_example.loc[np.random.choice(df_example.index, size=50, replace=False), col] = np.nan
    
    # Initialiser l'analyseur avec les données d'exemple
    analyzer = DataAnalyzer(df=df_example)
    
    # Exploration des données
    analyzer.explore_data()
    
    # Nettoyage des données
    analyzer.clean_data()
    
    # Analyse des caractéristiques
    analyzer.analyze_numerical_features()
    analyzer.analyze_categorical_features()
    
    # Création des visualisations
    analyzer.create_visualizations(output_dir='example_visualizations')
    
    # Génération du rapport
    analyzer.save_report(output_file='example_analysis_report.txt')
    
    print("\n" + "="*80)
    print("ANALYSE TERMINÉE AVEC SUCCÈS!")
    print("="*80)


if __name__ == "__main__":
    """
    Point d'entrée principal du script
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyse et visualisation de jeux de données')
    parser.add_argument('--file', type=str, help='Chemin vers le fichier de données')
    parser.add_argument('--example', action='store_true', help='Exécuter avec des données d\'exemple')
    
    args = parser.parse_args()
    
    if args.example:
        # Exécuter avec des données d'exemple
        example_usage()
    elif args.file:
        # Analyser un fichier spécifique
        if not os.path.exists(args.file):
            print(f"❌ Le fichier {args.file} n'existe pas")
        else:
            analyzer = DataAnalyzer(file_path=args.file)
            analyzer.explore_data()
            analyzer.clean_data()
            analyzer.analyze_numerical_features()
            analyzer.analyze_categorical_features()
            analyzer.create_visualizations()
            analyzer.save_report()
    else:
        # Mode interactif
        print("\n📊 SCRIPT D'ANALYSE ET VISUALISATION DE DONNÉES")
        print("="*80)
        
        choice = input("\nChoisissez une option:\n1. Analyser un fichier\n2. Exécuter avec des données d'exemple\n3. Quitter\n\nVotre choix (1-3): ")
        
        if choice == '1':
            file_path = input("Entrez le chemin vers votre fichier (CSV, Excel, JSON, Parquet): ")
            if os.path.exists(file_path):
                analyzer = DataAnalyzer(file_path=file_path)
                analyzer.explore_data()
                
                clean_choice = input("\nVoulez-vous nettoyer les données? (o/n): ")
                if clean_choice.lower() == 'o':
                    analyzer.clean_data()
                
                analyzer.analyze_numerical_features()
                analyzer.analyze_categorical_features()
                
                viz_choice = input("\nVoulez-vous créer des visualisations? (o/n): ")
                if viz_choice.lower() == 'o':
                    output_dir = input("Répertoire de sortie (défaut: 'visualizations'): ") or 'visualizations'
                    analyzer.create_visualizations(output_dir=output_dir)
                
                report_choice = input("\nVoulez-vous générer un rapport? (o/n): ")
                if report_choice.lower() == 'o':
                    output_file = input("Nom du fichier de rapport (défaut: 'data_analysis_report.txt'): ") or 'data_analysis_report.txt'
                    analyzer.save_report(output_file=output_file)
            else:
                print(f"❌ Le fichier {file_path} n'existe pas")
        
        elif choice == '2':
            example_usage()
        
        elif choice == '3':
            print("Au revoir!")
        
        else:
            print("❌ Choix invalide")