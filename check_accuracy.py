"""
Car Recommendation System — Accuracy Check Script
"""
import os, joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_squared_error, r2_score,
                             mean_absolute_error, mean_absolute_percentage_error,
                             silhouette_score)
from sklearn.metrics.pairwise import cosine_similarity

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model')

# Load artifacts
df = joblib.load(os.path.join(MODEL_DIR, 'cleaned_data.pkl'))
feature_matrix = joblib.load(os.path.join(MODEL_DIR, 'feature_matrix.pkl'))
rf_model = joblib.load(os.path.join(MODEL_DIR, 'rf_model.pkl'))
col_info = joblib.load(os.path.join(MODEL_DIR, 'feature_columns.pkl'))
metadata = joblib.load(os.path.join(MODEL_DIR, 'metadata.pkl'))
scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
kmeans = joblib.load(os.path.join(MODEL_DIR, 'kmeans_model.pkl'))

NUMERIC_COLS = col_info['numeric_cols']
rf_features = col_info.get('rf_features', [c for c in NUMERIC_COLS if c != 'price_lakh'])

print('=' * 65)
print('  CAR RECOMMENDATION SYSTEM - ACCURACY REPORT')
print('=' * 65)

# 1. Dataset overview
print('\nDATASET OVERVIEW')
print(f'  Rows: {df.shape[0]}')
print(f'  Columns: {df.shape[1]}')
print(f'  Feature Matrix Shape: {feature_matrix.shape}')

# 2. Random Forest Regressor (Price Prediction)
print('\n' + '-' * 65)
print('RANDOM FOREST REGRESSOR - Price Prediction Accuracy')
print('-' * 65)

X_rf = df[rf_features].values
y_rf = df['price_lakh'].values
X_train, X_test, y_train, y_test = train_test_split(X_rf, y_rf, test_size=0.2, random_state=42)

y_pred_train = rf_model.predict(X_train)
y_pred_test  = rf_model.predict(X_test)

# Train metrics
rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
mae_train  = mean_absolute_error(y_train, y_pred_train)
r2_train   = r2_score(y_train, y_pred_train)
mape_train = mean_absolute_percentage_error(y_train, y_pred_train) * 100

# Test metrics
rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
mae_test  = mean_absolute_error(y_test, y_pred_test)
r2_test   = r2_score(y_test, y_pred_test)
mape_test = mean_absolute_percentage_error(y_test, y_pred_test) * 100

acc_train = 100 - mape_train
acc_test  = 100 - mape_test

header = f"  {'Metric':<30} {'Train':>10} {'Test':>10}"
sep    = f"  {'-'*30} {'-'*10} {'-'*10}"
print(f'\n{header}')
print(sep)
print(f"  {'R2 Score':<30} {r2_train:>10.4f} {r2_test:>10.4f}")
print(f"  {'RMSE (Lakhs)':<30} {rmse_train:>10.4f} {rmse_test:>10.4f}")
print(f"  {'MAE (Lakhs)':<30} {mae_train:>10.4f} {mae_test:>10.4f}")
print(f"  {'MAPE (%)':<30} {mape_train:>9.2f}% {mape_test:>9.2f}%")
print(f"  {'Accuracy (100-MAPE) %':<30} {acc_train:>9.2f}% {acc_test:>9.2f}%")

# 3. Feature Importance
print(f'\n  Top Feature Importances:')
importances = rf_model.feature_importances_
feat_imp = sorted(zip(rf_features, importances), key=lambda x: x[1], reverse=True)
for name, imp in feat_imp:
    bar = '#' * int(imp * 50)
    print(f'    {name:<25} {imp:.4f} {bar}')

# 4. Cosine Similarity (Content-Based Filtering)
print('\n' + '-' * 65)
print('CONTENT-BASED FILTERING - Cosine Similarity Quality')
print('-' * 65)

sim_matrix = cosine_similarity(feature_matrix)
np.fill_diagonal(sim_matrix, 0)

avg_sim = sim_matrix.mean()
max_sim = sim_matrix.max()
min_sim = sim_matrix.min()

print(f'  Average pairwise similarity: {avg_sim:.4f}')
print(f'  Max pairwise similarity:     {max_sim:.4f}')
print(f'  Min pairwise similarity:     {min_sim:.4f}')

# Sample recommendations
print(f'\n  Sample Recommendation Quality (Top-5 for 3 random cars):')
np.random.seed(42)
sample_indices = np.random.choice(len(df), 3, replace=False)
for idx in sample_indices:
    car_name = df.iloc[idx]['car_name']
    sims = sim_matrix[idx]
    top5_idx = sims.argsort()[-5:][::-1]
    top5_names = df.iloc[top5_idx]['car_name'].values
    top5_scores = sims[top5_idx]
    print(f'\n    Query: {car_name}')
    for name, score in zip(top5_names, top5_scores):
        print(f'      -> {name:<35} (similarity: {score:.4f})')

# 5. K-Means Clustering
print('\n' + '-' * 65)
print('K-MEANS CLUSTERING - Cluster Distribution')
print('-' * 65)

cluster_counts = df['cluster'].value_counts().sort_index()
sil_score = silhouette_score(feature_matrix, df['cluster'],
                             sample_size=min(5000, len(df)))

print(f'  Number of clusters: {kmeans.n_clusters}')
print(f'  Silhouette Score:   {sil_score:.4f} (closer to 1 = better)')
print(f'  Inertia:            {kmeans.inertia_:.2f}')
print(f'\n  Cluster sizes:')
for c_id, count in cluster_counts.items():
    bar = '#' * (count // 50)
    print(f'    Cluster {c_id}: {count:>5} cars {bar}')

# 6. Stored metadata
print('\n' + '-' * 65)
print('STORED MODEL METADATA (from training)')
print('-' * 65)
print(f"  RMSE (stored):     {metadata['rmse']:.4f}")
print(f"  MAE (stored):      {metadata['mae']:.4f}")
print(f"  R2 Score (stored): {metadata['r2_score']:.4f}")

print('\n' + '=' * 65)
print('  ACCURACY CHECK COMPLETE')
print('=' * 65)
