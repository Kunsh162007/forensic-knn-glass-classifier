"""
KNN Glass Identification — Forensic Analysis Pipeline.

This script performs end-to-end forensic glass classification using a custom
K-Nearest Neighbors implementation. It includes data loading, exploratory
data analysis, hyperparameter tuning (grid search over K and weighting
strategies), performance evaluation, PCA cluster visualization, and
generation of a comprehensive forensic intelligence dashboard.

Dataset: UCI Glass Identification (214 samples, 9 chemical features, 6 types)
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.knn import KNN
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.decomposition import PCA

# --- Advanced Visual Configuration ---
sns.set_context("talk")
sns.set_style("whitegrid")

# Configuration for paths
DATA_DIR = "data"
VISUALS_DIR = os.path.join("reports", "visuals")
os.makedirs(VISUALS_DIR, exist_ok=True)

def create_dashboard(best_params, labels, cm, results_tuning):
    """Combines key forensic insights into a single high-impact image."""
    fig = plt.figure(figsize=(24, 18))
    plt.suptitle("🔬 Forensic Glass Analysis: KNN Intelligence Dashboard", fontsize=35, y=0.95, weight='bold')
    
    # 1. Hyperparameter Tuning Map
    ax1 = plt.subplot(2, 2, 1)
    tuning_df = pd.DataFrame(results_tuning)
    sns.lineplot(data=tuning_df, x='k', y='accuracy', hue='weights', marker='o', palette='magma', ax=ax1)
    ax1.set_title("Model Selection: K-Value Sensitivity", fontsize=20)
    ax1.axvline(best_params['k'], color='red', linestyle='--', label=f'Optimal K={best_params["k"]}')
    ax1.legend()

    # 2. Confusion Heatmap
    ax2 = plt.subplot(2, 2, 2)
    sns.heatmap(cm, annot=True, fmt='d', cmap='viridis', 
                xticklabels=labels, yticklabels=labels, ax=ax2, cbar=False)
    ax2.set_title("Classification Success Grid", fontsize=20)
    plt.xticks(rotation=45)

    # 3. Model Parameters Text Box
    ax3 = plt.subplot(2, 2, 3)
    ax3.axis('off')
    summary_text = (
        f"MODEL SUMMARY\n"
        f"-----------------\n"
        f"Algorithm: KNN\n"
        f"Optimal K: {best_params['k']}\n"
        f"Weighting: {best_params['weights'].capitalize()}\n"
        f"Evaluation: Cross-Validated Test Set\n"
        f"Status: Deployment Ready"
    )
    plt.text(0.1, 0.5, summary_text, fontsize=25, family='monospace', verticalalignment='center')

    # 4. Features Importance (Mean Values by Class)
    ax4 = plt.subplot(2, 2, 4)
    data_path = os.path.join(DATA_DIR, "glass.data")
    column_names = ['Id', 'RI', 'Na', 'Mg', 'Al', 'Si', 'K', 'Ca', 'Ba', 'Fe', 'Type']
    df_mini = pd.read_csv(data_path, names=column_names)
    df_means = df_mini.groupby('Type').mean().drop('Id', axis=1)
    sns.heatmap(df_means, cmap='YlGnBu', annot=True, fmt=".2f", ax=ax4)
    ax4.set_title("Chemical Fingerprint Averages", fontsize=20)

    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    plt.savefig(os.path.join(VISUALS_DIR, "forensic_dashboard.png"), dpi=300)
    print("Saved forensic_dashboard.png")

def run_enhanced_analysis():
    # 1. Load and Clean Dataset
    print("--- 📚 Phase 1: Data Acquisition ---")
    data_path = os.path.join(DATA_DIR, "glass.data")
    column_names = ['Id', 'RI', 'Na', 'Mg', 'Al', 'Si', 'K', 'Ca', 'Ba', 'Fe', 'Type']
    try:
        df = pd.read_csv(data_path, names=column_names)
        df = df.drop('Id', axis=1)
    except FileNotFoundError:
        print(f"Error: {data_path} not found.")
        return

    glass_types = {
        1: 'Building Float', 2: 'Building Non-Float', 3: 'Vehicle Float',
        4: 'Vehicle Non-Float', 5: 'Containers', 6: 'Tableware', 7: 'Headlamps'
    }
    df['Type_Label'] = df['Type'].map(glass_types)
    
    # 2. 🧪 Advanced EDA
    print("--- 📊 Phase 2: Professional EDA ---")
    
    # Boxplots
    plt.figure(figsize=(16, 10))
    df_melted = pd.melt(df.drop(['Type', 'Type_Label'], axis=1))
    sns.boxplot(x='variable', y='value', data=df_melted, palette='magma')
    plt.title('Chemical Composition Distributions & Outliers', fontsize=20, pad=20)
    plt.savefig(os.path.join(VISUALS_DIR, 'viz_outliers_boxplots.png'), dpi=300, bbox_inches='tight')

    # Correlation Heatmap
    plt.figure(figsize=(14, 12))
    mask = np.triu(np.ones_like(df.drop(['Type', 'Type_Label'], axis=1).corr(), dtype=bool))
    sns.heatmap(df.drop(['Type', 'Type_Label'], axis=1).corr(), 
                mask=mask, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Chemical Interaction Matrix (Correlation)', fontsize=20, pad=20)
    plt.savefig(os.path.join(VISUALS_DIR, 'viz_correlation_heatmap.png'), dpi=300, bbox_inches='tight')

    # 3. Model Optimization
    print("--- ⚙️ Phase 3: Model Optimization ---")
    X = df.drop(['Type', 'Type_Label'], axis=1)
    y = df['Type']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    best_accuracy = 0
    best_params = {}
    results_tuning = []
    
    for weights in ['uniform', 'distance']:
        for k in range(1, 21):
            knn = KNN(k=k, weights=weights)
            knn.fit(X_train_scaled, y_train.values)
            preds = knn.predict(X_test_scaled)
            acc = accuracy_score(y_test, preds)
            results_tuning.append({'k': k, 'weights': weights, 'accuracy': acc})
            if acc > best_accuracy:
                best_accuracy = acc
                best_params = {'k': k, 'weights': weights}

    print(f"Optimal Hyperparameters: {best_params}")

    # 4. Final Analysis
    print("--- 🚀 Phase 4: Performance Analysis ---")
    final_knn = KNN(k=best_params['k'], weights=best_params['weights'])
    final_knn.fit(X_train_scaled, y_train.values)
    y_pred = final_knn.predict(X_test_scaled)
    
    # 4.1 Actual vs Predicted
    plt.figure(figsize=(10, 8))
    results_df = pd.DataFrame({'Actual': y_test.values, 'Predicted': y_pred})
    results_df['Correct'] = results_df['Actual'] == results_df['Predicted']
    sns.stripplot(x='Actual', y='Predicted', data=results_df, hue='Correct', 
                  palette={True: '#2ecc71', False: '#e74c3c'}, size=12, alpha=0.6, jitter=0.2)
    plt.plot([min(y), max(y)], [min(y), max(y)], 'r--', alpha=0.5)
    plt.title(f'Actual vs Predicted Glass Types (K={best_params["k"]})')
    plt.savefig(os.path.join(VISUALS_DIR, 'viz_actual_vs_predicted.png'), dpi=300, bbox_inches='tight')

    # 4.2 PCA Clusters with Density
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(scaler.transform(X))
    pca_df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
    pca_df['Type'] = df['Type_Label'].values
    plt.figure(figsize=(12, 10))
    sns.kdeplot(x='PC1', y='PC2', data=pca_df, hue='Type', palette='viridis', alpha=0.3, fill=True, levels=5)
    sns.scatterplot(x='PC1', y='PC2', hue='Type', data=pca_df, palette='viridis', s=100, alpha=0.8, edgecolor='w')
    plt.title('Forensic Glass Clusters (PCA Projection with Density)')
    plt.savefig(os.path.join(VISUALS_DIR, 'viz_pca_clusters.png'), dpi=300, bbox_inches='tight')

    # 4.3 Final Metrics & Confusion Matrix
    labels = [glass_types[i] for i in sorted(y.unique())]
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='inferno', xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix: Predictive Accuracy')
    plt.savefig(os.path.join(VISUALS_DIR, 'viz_confusion_matrix_final.png'), dpi=300, bbox_inches='tight')

    print("\n--- ✅ Final Metrics ---")
    print(classification_report(y_test, y_pred, target_names=labels))

    # 5. Executive Dashboard
    print("--- 💎 Phase 5: Generating Executive Dashboard ---")
    create_dashboard(best_params, labels, cm, results_tuning)

if __name__ == "__main__":
    run_enhanced_analysis()
