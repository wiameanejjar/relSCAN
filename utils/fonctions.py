import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import pandas as pd

def visualize_features(df_features, output_dir="features_output"):
    
    """Crée des visualisations des features"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Distribution des labels
    plt.figure(figsize=(10, 6))
    label_counts = df_features['gold_label'].value_counts()
    colors = ['#FF6B6B', '#4ECDC4']
    plt.pie(label_counts.values, labels=['Non-CID (0)', 'CID (1)'], 
            autopct='%1.1f%%', colors=colors, startangle=90)
    plt.title('Distribution des Relations CID vs Non-CID', fontsize=14, fontweight='bold')
    plt.savefig(os.path.join(output_dir, 'distribution_labels.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. Heatmap de corrélation (top 20 features)
    numeric_cols = df_features.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) > 1:
        plt.figure(figsize=(12, 10))
        # Prendre les 20 features les plus corrélées avec le label
        if 'gold_label' in df_features.columns:
            corr_with_label = df_features[numeric_cols].corr()['gold_label'].abs().sort_values(ascending=False)
            top_features = corr_with_label.index[:21].tolist()  # 20 + gold_label
        
        corr_matrix = df_features[top_features].corr()
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        sns.heatmap(corr_matrix, mask=mask, annot=False, cmap='coolwarm', 
                   center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
        plt.title('Matrice de Corrélation (Top 20 Features)', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'), dpi=300, bbox_inches='tight')
        plt.show()
    
    # 3. Distribution des distances token
    distance_features = ['token_distance_args', 'token_distance_arg1_rel', 'token_distance_arg2_rel']
    distance_features = [f for f in distance_features if f in df_features.columns]
    
    if distance_features:
        fig, axes = plt.subplots(1, len(distance_features), figsize=(15, 5))
        if len(distance_features) == 1:
            axes = [axes]
        
        for i, feat in enumerate(distance_features):
            axes[i].hist(df_features[feat], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
            axes[i].set_title(f'Distribution de {feat}', fontsize=12)
            axes[i].set_xlabel('Distance (tokens)')
            axes[i].set_ylabel('Fréquence')
            axes[i].grid(True, alpha=0.3)
        
        plt.suptitle('Distribution des Distances Token', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'token_distances.png'), dpi=300, bbox_inches='tight')
        plt.show()
    
    # 4. Boxplot des features importantes par label
    important_num_features = ['num_rels', 'num_verbs_between', 'num_chemicals_in_sentence', 
                             'num_diseases_in_sentence']
    important_num_features = [f for f in important_num_features if f in df_features.columns]
    
    if important_num_features and 'gold_label' in df_features.columns:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        for i, feat in enumerate(important_num_features[:4]):
            data_to_plot = [df_features[df_features['gold_label'] == 0][feat].dropna(),
                           df_features[df_features['gold_label'] == 1][feat].dropna()]
            
            axes[i].boxplot(data_to_plot, labels=['Non-CID', 'CID'])
            axes[i].set_title(f'{feat} par Classe', fontsize=12)
            axes[i].set_ylabel('Valeur')
            axes[i].grid(True, alpha=0.3)
        
        plt.suptitle('Distribution des Features Numériques par Classe', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'features_by_class.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        
        
def plot_rf_feature_importance(grid_search, feature_names=None, top_n=20):
    """
    Affiche les importances des features d'un RandomForest après GridSearchCV.
    
    Parameters:
    -----------
    grid_search : GridSearchCV
        L'objet GridSearchCV déjà entraîné avec un RandomForestClassifier.
    feature_names : list or None
        Liste des noms de features correspondant à X_train. Si None, utilise des indices.
    top_n : int
        Nombre de features les plus importantes à afficher.
    """
    # Récupérer le meilleur estimateur
    best_rf = grid_search.best_estimator_
    
    # Récupérer les importances
    importances = best_rf.feature_importances_
    
    if feature_names is None:
        feature_names = [f'feature_{i}' for i in range(len(importances))]
    
    # Créer un DataFrame pour trier facilement
    feat_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values(by='importance', ascending=False)
    
    # Afficher les top_n features
    top_feats = feat_df.head(top_n)
    
    plt.figure(figsize=(10, 6))
    plt.barh(top_feats['feature'][::-1], top_feats['importance'][::-1], color='skyblue')
    plt.xlabel("Importance")
    plt.title("Top {} Feature Importances (RandomForest)".format(top_n))
    plt.tight_layout()
    plt.show()


## retourner les features names apres le processeur
def get_feature_names_from_preprocessor(preprocessor):
    all_features = []

    for name, transformer, cols in preprocessor.transformers_:

        # Cas 1 : passthrough
        if transformer == 'passthrough':
            all_features.extend(cols)
            continue

        # Cas 2 : transformer = Pipeline
        if hasattr(transformer, 'named_steps'):
            last_step = transformer.named_steps[list(transformer.named_steps.keys())[-1]]

            # Si le dernier step a get_feature_names_out
            if hasattr(last_step, 'get_feature_names_out'):
                try:
                    fn = last_step.get_feature_names_out()
                except TypeError:
                    fn = last_step.get_feature_names_out(cols)
                
                # Préfix : tfidf_chemical_mention__token_xxx
                fn = [f"{name}__{f}" for f in fn]
                all_features.extend(fn)
            
            else:
                # Sinon feature = nom de colonne
                all_features.extend(cols)

        # Cas 3 : transformer simple (rare)
        else:
            if hasattr(transformer, 'get_feature_names_out'):
                fn = transformer.get_feature_names_out(cols)
                fn = [f"{name}__{f}" for f in fn]
                all_features.extend(fn)
            else:
                all_features.extend(cols)

    return all_features
def flatten_array(X):
    return X.ravel()
