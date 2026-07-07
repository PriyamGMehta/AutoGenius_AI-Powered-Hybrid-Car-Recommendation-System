"""
=============================================================================
 Car Recommendation System — Model Training Script
=============================================================================
 This script performs:
   1. Data loading & cleaning
   2. Categorical encoding (OneHot + Label)
   3. Feature scaling (MinMaxScaler)
   4. Content-Based Filtering feature matrix (for cosine similarity)
   5. Random Forest model for feature importance analysis
   6. Saves all artifacts (scaler, encoder, matrix, model) via Joblib
=============================================================================
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server use
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib

warnings.filterwarnings('ignore')

# ─────────────────────────── Paths ───────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, 'dataset', 'indian_car_dataset_10000.xlsx')
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, 'static', 'images')

# ─────────────────────────── 1. Load Data ───────────────────────────
print("=" * 60)
print("  CAR RECOMMENDATION SYSTEM — MODEL TRAINING")
print("=" * 60)

print("\n[1/7] Loading dataset...")
if not os.path.exists(DATASET_PATH):
    print(f"ERROR: Dataset not found at {DATASET_PATH}")
    sys.exit(1)

df = pd.read_excel(DATASET_PATH)
print(f"  ✓ Loaded {df.shape[0]} rows × {df.shape[1]} columns")
print(f"  ✓ Columns: {df.columns.tolist()}")

# ─────────────────────────── 2. Data Cleaning ───────────────────────────
print("\n[2/7] Cleaning data...")

# Check for missing values
null_counts = df.isnull().sum()
if null_counts.sum() > 0:
    print(f"  ⚠ Found missing values:\n{null_counts[null_counts > 0]}")
    # Fill numeric columns with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
    # Fill categorical columns with mode
    cat_cols = df.select_dtypes(include=['object', 'string']).columns
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)
    print("  ✓ Missing values handled (median for numeric, mode for categorical)")
else:
    print("  ✓ No missing values found — dataset is clean!")

# Remove exact duplicates if any
dup_count = df.duplicated().sum()
if dup_count > 0:
    df.drop_duplicates(inplace=True)
    print(f"  ✓ Removed {dup_count} duplicate rows")
else:
    print("  ✓ No duplicate rows found")

# Ensure correct dtypes
df['feature_flag'] = df['feature_flag'].astype(str).str.strip()
df['brand'] = df['brand'].astype(str).str.strip()
df['fuel'] = df['fuel'].astype(str).str.strip()
df['transmission'] = df['transmission'].astype(str).str.strip()
df['segment'] = df['segment'].astype(str).str.strip()

print(f"  ✓ Final dataset: {df.shape[0]} rows × {df.shape[1]} columns")

# ─────────────────────────── 3. Encoding ───────────────────────────
print("\n[3/7] Encoding categorical variables...")

# Label encode feature_flag (binary: Yes=1, No=0)
le_feature = LabelEncoder()
df['feature_flag_encoded'] = le_feature.fit_transform(df['feature_flag'])
print(f"  ✓ feature_flag encoded: {dict(zip(le_feature.classes_, le_feature.transform(le_feature.classes_)))}")

# Define columns for the recommendation feature matrix
CATEGORICAL_COLS = ['brand', 'fuel', 'transmission', 'segment']
NUMERIC_COLS = [
    'price_lakh', 'seating_capacity', 'engine_cc', 'mileage',
    'power_bhp', 'torque_nm', 'safety_rating', 'airbags',
    'boot_space_l', 'ground_clearance_mm', 'maintenance_cost_year',
    'feature_flag_encoded'
]

# One-Hot Encode categorical columns
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
cat_encoded = ohe.fit_transform(df[CATEGORICAL_COLS])
cat_feature_names = ohe.get_feature_names_out(CATEGORICAL_COLS)
print(f"  ✓ One-Hot Encoded {len(CATEGORICAL_COLS)} columns → {len(cat_feature_names)} features")

# ─────────────────────────── 4. Feature Scaling ───────────────────────────
print("\n[4/7] Scaling numeric features...")

scaler = MinMaxScaler()
num_scaled = scaler.fit_transform(df[NUMERIC_COLS])
print(f"  ✓ MinMaxScaler applied to {len(NUMERIC_COLS)} numeric columns")

# ─────────────────────────── 5. Build Feature Matrix ───────────────────────────
print("\n[5/7] Building feature matrix for Content-Based Filtering...")

# Combine scaled numerics + one-hot encoded categoricals
feature_matrix = np.hstack([num_scaled, cat_encoded])
all_feature_names = list(NUMERIC_COLS) + list(cat_feature_names)

print(f"  ✓ Feature matrix shape: {feature_matrix.shape}")
print(f"  ✓ Total features: {len(all_feature_names)}")

# ─────────────────────────── 6. Random Forest for Feature Importance ───────────────────────────
print("\n[6/7] Training Random Forest for feature importance analysis...")

# Use price_lakh as target for feature importance analysis
# Features: all columns except price_lakh and identifiers
rf_features = [c for c in NUMERIC_COLS if c != 'price_lakh']
X_rf = df[rf_features].values
y_rf = df['price_lakh'].values

X_train, X_test, y_train, y_test = train_test_split(X_rf, y_rf, test_size=0.2, random_state=42)

rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

# Evaluation
y_pred = rf_model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"  ✓ Random Forest trained successfully")
print(f"  ✓ RMSE: {rmse:.4f}")
print(f"  ✓ MAE:  {mae:.4f}")
print(f"  ✓ R² Score: {r2:.4f}")

# Feature Importance Visualization
importances = rf_model.feature_importances_
feat_imp_df = pd.DataFrame({
    'Feature': rf_features,
    'Importance': importances
}).sort_values('Importance', ascending=True)

os.makedirs(STATIC_DIR, exist_ok=True)
fig, ax = plt.subplots(figsize=(10, 6))
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(feat_imp_df)))
ax.barh(feat_imp_df['Feature'], feat_imp_df['Importance'], color=colors)
ax.set_xlabel('Importance Score', fontsize=12)
ax.set_title('Feature Importance — Random Forest Analysis', fontsize=14, fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
chart_path = os.path.join(STATIC_DIR, 'feature_importance.png')
plt.savefig(chart_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Feature importance chart saved to {chart_path}")

# ─────────────────────────── 6b. K-Means Clustering ───────────────────────────
print("\n[6b/7] Training K-Means Clustering for similar car groups...")

from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(feature_matrix)
cluster_counts = df['cluster'].value_counts().sort_index()
for c_id, c_count in cluster_counts.items():
    print(f"  ✓ Cluster {c_id}: {c_count} cars")

# Save K-Means model
kmeans_path = os.path.join(MODEL_DIR, 'kmeans_model.pkl')
joblib.dump(kmeans, kmeans_path)
print(f"  ✓ K-Means Model → {kmeans_path}")

# ─────────────────────────── 7. Save All Artifacts ───────────────────────────
print("\n[7/7] Saving model artifacts...")

# Save cleaned dataframe (now includes cluster column)
cleaned_df_path = os.path.join(MODEL_DIR, 'cleaned_data.pkl')
joblib.dump(df, cleaned_df_path)
print(f"  ✓ Cleaned DataFrame → {cleaned_df_path}")

# Save feature matrix
matrix_path = os.path.join(MODEL_DIR, 'feature_matrix.pkl')
joblib.dump(feature_matrix, matrix_path)
print(f"  ✓ Feature Matrix → {matrix_path}")

# Save scaler
scaler_path = os.path.join(MODEL_DIR, 'scaler.pkl')
joblib.dump(scaler, scaler_path)
print(f"  ✓ MinMaxScaler → {scaler_path}")

# Save OneHotEncoder
ohe_path = os.path.join(MODEL_DIR, 'ohe_encoder.pkl')
joblib.dump(ohe, ohe_path)
print(f"  ✓ OneHotEncoder → {ohe_path}")

# Save LabelEncoder for feature_flag
le_path = os.path.join(MODEL_DIR, 'label_encoder_feature.pkl')
joblib.dump(le_feature, le_path)
print(f"  ✓ LabelEncoder → {le_path}")

# Save Random Forest model
rf_path = os.path.join(MODEL_DIR, 'rf_model.pkl')
joblib.dump(rf_model, rf_path)
print(f"  ✓ RandomForest Model → {rf_path}")

# Save feature column names
cols_path = os.path.join(MODEL_DIR, 'feature_columns.pkl')
joblib.dump({
    'numeric_cols': NUMERIC_COLS,
    'categorical_cols': CATEGORICAL_COLS,
    'all_feature_names': all_feature_names,
    'rf_features': rf_features
}, cols_path)
print(f"  ✓ Feature Columns → {cols_path}")

# Build chart data for dashboard
brand_avg = df.groupby('brand').agg({
    'price_lakh': 'mean', 'mileage': 'mean', 'safety_rating': 'mean',
    'power_bhp': 'mean', 'car_name': 'count'
}).rename(columns={'car_name': 'count'}).round(2)

segment_avg = df.groupby('segment').agg({
    'price_lakh': 'mean', 'mileage': 'mean', 'safety_rating': 'mean', 'car_name': 'count'
}).rename(columns={'car_name': 'count'}).round(2)

fuel_dist = df['fuel'].value_counts().to_dict()
trans_dist = df['transmission'].value_counts().to_dict()

# Save metadata with chart data
metadata = {
    'dataset_shape': df.shape,
    'n_features': len(all_feature_names),
    'rmse': rmse,
    'mae': mae,
    'r2_score': r2,
    'brands': sorted(df['brand'].unique().tolist()),
    'segments': sorted(df['segment'].unique().tolist()),
    'fuels': sorted(df['fuel'].unique().tolist()),
    'transmissions': sorted(df['transmission'].unique().tolist()),
    'seating_options': sorted(df['seating_capacity'].unique().tolist()),
    'price_range': [float(df['price_lakh'].min()), float(df['price_lakh'].max())],
    'mileage_range': [float(df['mileage'].min()), float(df['mileage'].max())],
    'safety_range': [float(df['safety_rating'].min()), float(df['safety_rating'].max())],
    'power_range': [int(df['power_bhp'].min()), int(df['power_bhp'].max())],
    'boot_range': [int(df['boot_space_l'].min()), int(df['boot_space_l'].max())],
    'feature_importance': dict(zip(feat_imp_df['Feature'].tolist(), feat_imp_df['Importance'].tolist())),
    'brand_avg': brand_avg.to_dict('index'),
    'segment_avg': segment_avg.to_dict('index'),
    'fuel_dist': fuel_dist,
    'trans_dist': trans_dist,
    'price_bins': np.histogram(df['price_lakh'], bins=20)[0].tolist(),
    'price_bin_edges': np.histogram(df['price_lakh'], bins=20)[1].round(1).tolist(),
}
meta_path = os.path.join(MODEL_DIR, 'metadata.pkl')
joblib.dump(metadata, meta_path)
print(f"  ✓ Metadata → {meta_path}")

print("\n" + "=" * 60)
print("  ✅ ALL ARTIFACTS SAVED SUCCESSFULLY!")
print("=" * 60)
print(f"\nModel directory: {MODEL_DIR}")
print("Files created:")
for f in os.listdir(MODEL_DIR):
    if f.endswith('.pkl') or f.endswith('.py'):
        fpath = os.path.join(MODEL_DIR, f)
        size = os.path.getsize(fpath)
        print(f"  📁 {f} ({size:,} bytes)")
print("\nNext step: Run 'python app.py' to start the Flask server.")
