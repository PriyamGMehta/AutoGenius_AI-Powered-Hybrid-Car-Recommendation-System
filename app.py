"""
=============================================================================
 AutoGenius — AI Car Recommendation System (Full Feature Backend)
=============================================================================
 Routes:
   GET  /              → Main page with filters
   POST /recommend      → Generate Top 5 recommendations
   POST /compare        → Compare two cars side by side (JSON)
   GET  /download-pdf   → Download recommendations as PDF
   GET  /download-excel  → Download recommendations as Excel
   GET  /dashboard      → Data visualizations dashboard
   POST /predict-price  → Predict fair price for a car
   GET  /similar/<idx>  → Get similar cars via K-Means clustering
   POST /nlp-search     → Natural language search
   GET  /car-names      → Autocomplete car names
   GET  /api/chart-data  → Chart data for dashboard
   POST /signup         → User signup
   POST /login          → User login
   GET  /logout         → Logout
   GET  /history        → View recommendation history
=============================================================================
"""

import os
import re
import json
import sqlite3
import hashlib
import numpy as np
import pandas as pd
from flask import (Flask, render_template, request, jsonify,
                   session, send_file, redirect, url_for, flash)
from sklearn.metrics.pairwise import cosine_similarity
import joblib
from fpdf import FPDF
import tempfile
from functools import wraps
import warnings

# Suppress sklearn InconsistentVersionWarning
try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except ImportError:
    pass

# ─────────────────────────── App Setup ───────────────────────────
app = Flask(__name__)
app.secret_key = 'car_recommendation_secret_key_2024'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'model')
DB_PATH = os.path.join(BASE_DIR, 'users.db')

# ─────────────────────────── Load Model Artifacts ───────────────────────────
print("Loading model artifacts...")
df = joblib.load(os.path.join(MODEL_DIR, 'cleaned_data.pkl'))
feature_matrix = joblib.load(os.path.join(MODEL_DIR, 'feature_matrix.pkl'))
scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
ohe = joblib.load(os.path.join(MODEL_DIR, 'ohe_encoder.pkl'))
le_feature = joblib.load(os.path.join(MODEL_DIR, 'label_encoder_feature.pkl'))
col_info = joblib.load(os.path.join(MODEL_DIR, 'feature_columns.pkl'))
metadata = joblib.load(os.path.join(MODEL_DIR, 'metadata.pkl'))
rf_model = joblib.load(os.path.join(MODEL_DIR, 'rf_model.pkl'))

# Load K-Means if available
kmeans_path = os.path.join(MODEL_DIR, 'kmeans_model.pkl')
kmeans = joblib.load(kmeans_path) if os.path.exists(kmeans_path) else None

print("All artifacts loaded successfully!")

NUMERIC_COLS = col_info['numeric_cols']
CATEGORICAL_COLS = col_info['categorical_cols']
RF_FEATURES = col_info.get('rf_features', [c for c in NUMERIC_COLS if c != 'price_lakh'])

# ─────────────────────────── SQLite Auth Setup ───────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        params TEXT,
        results TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id)
    )''')
    conn.commit()
    conn.close()

init_db()

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login_page'))
        return f(*args, **kwargs)
    return decorated

# ─────────────────────────── Brand Website Mapping ───────────────────────────
BRAND_WEBSITES = {
    'Maruti': 'https://www.marutisuzuki.com/',
    'Tata': 'https://cars.tatamotors.com/',
    'Hyundai': 'https://www.hyundai.com/in/en',
    'Renault': 'https://www.renaultindia.com/',
    'BMW': 'https://www.bmw.in/',
    'MG': 'https://www.mgmotor.co.in/',
    'Kia': 'https://www.kia.com/in/',
    'Honda': 'https://www.hondacarindia.com/',
    'Volkswagen': 'https://www.volkswagen.co.in/',
    'Skoda': 'https://www.skoda-auto.co.in/',
    'Mahindra': 'https://auto.mahindra.com/',
    'Toyota': 'https://www.toyotabharat.com/',
    'Ford': 'https://www.india.ford.com/'
}


def generate_pros_cons(car):
    """Auto-generate pros and cons based on feature thresholds."""
    pros = []
    cons = []
    if car['mileage'] >= 22:
        pros.append('Excellent fuel efficiency')
    elif car['mileage'] >= 18:
        pros.append('Good fuel efficiency')
    else:
        cons.append('Below average fuel efficiency')
    if car['safety_rating'] >= 4.5:
        pros.append('Top-tier safety rating')
    elif car['safety_rating'] >= 4.0:
        pros.append('Good safety rating')
    else:
        cons.append('Average safety rating')
    if car['airbags'] >= 6:
        pros.append(f'{car["airbags"]} airbags for maximum protection')
    elif car['airbags'] <= 2:
        cons.append('Limited airbag count')
    if car['price_lakh'] <= 8:
        pros.append('Budget-friendly price')
    elif car['price_lakh'] >= 30:
        cons.append('Premium pricing')
    if car['power_bhp'] >= 140:
        pros.append('Powerful engine performance')
    elif car['power_bhp'] <= 70:
        cons.append('Low engine power')
    if car['boot_space_l'] >= 400:
        pros.append('Spacious boot for luggage')
    elif car['boot_space_l'] <= 200:
        cons.append('Limited boot space')
    if car['maintenance_cost_year'] <= 5000:
        pros.append('Low annual maintenance cost')
    elif car['maintenance_cost_year'] >= 10000:
        cons.append('High maintenance costs')
    if car['feature_flag'] == 'Yes':
        pros.append('Loaded with premium features')
    else:
        cons.append('Basic feature set')
    if car['ground_clearance_mm'] >= 200:
        pros.append('Excellent ground clearance')
    if car['seating_capacity'] >= 7:
        pros.append('Ideal for large families (7-seater)')
    if len(pros) < 2:
        pros.append('Reliable brand')
    if len(cons) < 2:
        cons.append('Standard segment offering')
    return pros[:5], cons[:4]


def build_user_vector(params):
    """Build a feature vector from user inputs that matches the training matrix."""
    numeric_values = {}
    for col in NUMERIC_COLS:
        if col == 'feature_flag_encoded':
            numeric_values[col] = 1 if params.get('feature_flag', 'Yes') == 'Yes' else 0
        else:
            numeric_values[col] = df[col].median()

    if params.get('budget_min') and params.get('budget_max'):
        numeric_values['price_lakh'] = (float(params['budget_min']) + float(params['budget_max'])) / 2
    if params.get('mileage_pref'):
        numeric_values['mileage'] = float(params['mileage_pref'])
    if params.get('safety_pref'):
        numeric_values['safety_rating'] = float(params['safety_pref'])
    if params.get('power_pref'):
        numeric_values['power_bhp'] = float(params['power_pref'])
    if params.get('seating') and params['seating'] != 'Any':
        try:
            numeric_values['seating_capacity'] = int(params['seating'])
        except ValueError:
            pass
    if params.get('boot_space_pref'):
        numeric_values['boot_space_l'] = float(params['boot_space_pref'])
    if params.get('engine_pref'):
        numeric_values['engine_cc'] = float(params['engine_pref'])
    if params.get('torque_pref'):
        numeric_values['torque_nm'] = float(params['torque_pref'])
    if params.get('airbags_pref'):
        numeric_values['airbags'] = float(params['airbags_pref'])
    if params.get('clearance_pref'):
        numeric_values['ground_clearance_mm'] = float(params['clearance_pref'])
    if params.get('maintenance_pref'):
        numeric_values['maintenance_cost_year'] = float(params['maintenance_pref'])

    priority = params.get('priority', 'balanced')
    weight_multiplier = {}
    if priority == 'mileage':
        weight_multiplier = {'mileage': 2.0, 'maintenance_cost_year': 1.5}
    elif priority == 'safety':
        weight_multiplier = {'safety_rating': 2.5, 'airbags': 2.0}
    elif priority == 'performance':
        weight_multiplier = {'power_bhp': 2.0, 'torque_nm': 2.0, 'engine_cc': 1.5}
    elif priority == 'family':
        weight_multiplier = {'seating_capacity': 2.0, 'boot_space_l': 2.0, 'safety_rating': 1.5}

    num_df = pd.DataFrame([[numeric_values[col] for col in NUMERIC_COLS]], columns=NUMERIC_COLS)
    num_scaled = scaler.transform(num_df)

    for col, weight in weight_multiplier.items():
        if col in NUMERIC_COLS:
            idx = NUMERIC_COLS.index(col)
            num_scaled[0][idx] *= weight

    cat_values = {
        'brand': params.get('brand', 'Any'),
        'fuel': params.get('fuel', 'Any'),
        'transmission': params.get('transmission', 'Any'),
        'segment': params.get('segment', 'Any')
    }
    for key in cat_values:
        if cat_values[key] == 'Any' or not cat_values[key]:
            cat_values[key] = str(df[key].mode()[0])
    cat_df = pd.DataFrame([cat_values])
    cat_encoded = ohe.transform(cat_df)

    user_vector = np.hstack([num_scaled, cat_encoded])
    return user_vector


def get_recommendations(params, top_n=5):
    """Compute cosine similarity and return top N recommendations."""
    user_vector = build_user_vector(params)
    mask = pd.Series([True] * len(df))

    if params.get('budget_min'):
        mask &= df['price_lakh'] >= float(params['budget_min'])
    if params.get('budget_max'):
        mask &= df['price_lakh'] <= float(params['budget_max'])
    if params.get('fuel') and params['fuel'] != 'Any':
        mask &= df['fuel'] == params['fuel']
    if params.get('transmission') and params['transmission'] != 'Any':
        mask &= df['transmission'] == params['transmission']
    if params.get('segment') and params['segment'] != 'Any':
        mask &= df['segment'] == params['segment']
    if params.get('brand') and params['brand'] != 'Any':
        mask &= df['brand'] == params['brand']
    if params.get('seating') and params['seating'] != 'Any':
        try:
            mask &= df['seating_capacity'] == int(params['seating'])
        except ValueError:
            pass
    if params.get('feature_flag') and params['feature_flag'] != 'Any':
        mask &= df['feature_flag'] == params['feature_flag']

    filtered_indices = df[mask].index.tolist()
    if len(filtered_indices) == 0:
        return []

    filtered_matrix = feature_matrix[filtered_indices]
    similarities = cosine_similarity(user_vector, filtered_matrix)[0]
    top_indices = np.argsort(similarities)[::-1][:top_n]

    results = []
    for rank, idx in enumerate(top_indices):
        actual_idx = filtered_indices[idx]
        car = df.iloc[actual_idx]
        score = float(similarities[idx])
        pros, cons = generate_pros_cons(car)

        # Price prediction — is this fairly priced?
        car_rf_features = [float(car[c]) if c != 'feature_flag_encoded' else float(car.get('feature_flag_encoded', 0))
                          for c in RF_FEATURES]
        predicted_price = rf_model.predict([car_rf_features])[0]
        price_diff = float(car['price_lakh']) - predicted_price
        if price_diff < -1.5:
            price_verdict = 'Great Deal'
        elif price_diff < 0.5:
            price_verdict = 'Fairly Priced'
        elif price_diff < 2:
            price_verdict = 'Slightly Overpriced'
        else:
            price_verdict = 'Overpriced'

        results.append({
            'rank': rank + 1,
            'index': int(actual_idx),
            'car_name': str(car['car_name']),
            'brand': str(car['brand']),
            'price_lakh': float(car['price_lakh']),
            'predicted_price': round(predicted_price, 2),
            'price_verdict': price_verdict,
            'fuel': str(car['fuel']),
            'transmission': str(car['transmission']),
            'segment': str(car['segment']),
            'seating_capacity': int(car['seating_capacity']),
            'engine_cc': int(car['engine_cc']),
            'mileage': float(car['mileage']),
            'power_bhp': int(car['power_bhp']),
            'torque_nm': int(car['torque_nm']),
            'safety_rating': float(car['safety_rating']),
            'airbags': int(car['airbags']),
            'boot_space_l': int(car['boot_space_l']),
            'ground_clearance_mm': int(car['ground_clearance_mm']),
            'feature_flag': str(car['feature_flag']),
            'maintenance_cost_year': int(car['maintenance_cost_year']),
            'similarity_score': round(score * 100, 2),
            'cluster': int(car['cluster']) if 'cluster' in car.index else -1,
            'pros': pros,
            'cons': cons,
            'website': BRAND_WEBSITES.get(str(car['brand']), '#'),
            'badges': []
        })

    if results:
        best_value = min(results, key=lambda x: x['price_lakh'])
        best_value['badges'].append('Best Value')
        safest = max(results, key=lambda x: x['safety_rating'])
        safest['badges'].append('Safest Car')
        efficient = max(results, key=lambda x: x['mileage'])
        efficient['badges'].append('Most Fuel Efficient')

    return results


# ─────────────────────────── NLP Search Parser ───────────────────────────
def parse_nlp_query(query):
    """Parse natural language like 'safe SUV under 15 lakhs' into filter params."""
    params = {}
    query = query.lower().strip()

    # Budget extraction
    budget_match = re.search(r'under\s+(\d+)\s*(l|lakh|lakhs)?', query)
    if budget_match:
        params['budget_max'] = budget_match.group(1)
        params['budget_min'] = '1'
    budget_range = re.search(r'(\d+)\s*-\s*(\d+)\s*(l|lakh|lakhs)?', query)
    if budget_range:
        params['budget_min'] = budget_range.group(1)
        params['budget_max'] = budget_range.group(2)
    above_match = re.search(r'above\s+(\d+)\s*(l|lakh|lakhs)?', query)
    if above_match:
        params['budget_min'] = above_match.group(1)
        params['budget_max'] = '100'

    # Fuel type
    for fuel in ['petrol', 'diesel', 'electric', 'cng', 'hybrid']:
        if fuel in query:
            params['fuel'] = fuel.capitalize()
            break

    # Transmission
    if 'automatic' in query or 'auto' in query:
        params['transmission'] = 'Automatic'
    elif 'manual' in query:
        params['transmission'] = 'Manual'

    # Segment/Body type
    segment_map = {
        'suv': 'SUV', 'sedan': 'Sedan', 'hatchback': 'Hatchback',
        'mpv': 'MPV', 'coupe': 'Coupe', 'convertible': 'Convertible',
        'wagon': 'Wagon', 'pickup': 'Pickup'
    }
    for key, val in segment_map.items():
        if key in query:
            params['segment'] = val
            break

    # Brand
    for brand in metadata['brands']:
        if brand.lower() in query:
            params['brand'] = brand
            break

    # Priority keywords
    safety_words = ['safe', 'safety', 'secure', 'airbag']
    mileage_words = ['mileage', 'fuel efficient', 'economy', 'km/l']
    perf_words = ['fast', 'powerful', 'performance', 'speed', 'sporty']
    family_words = ['family', '7 seater', 'spacious', 'large']

    for w in safety_words:
        if w in query:
            params['priority'] = 'safety'
            break
    for w in mileage_words:
        if w in query:
            params['priority'] = 'mileage'
            break
    for w in perf_words:
        if w in query:
            params['priority'] = 'performance'
            break
    for w in family_words:
        if w in query:
            params['priority'] = 'family'
            break

    # Seating
    seat_match = re.search(r'(\d)\s*seat', query)
    if seat_match:
        params['seating'] = seat_match.group(1)

    # Set defaults
    params.setdefault('budget_min', str(metadata['price_range'][0]))
    params.setdefault('budget_max', str(metadata['price_range'][1]))
    params.setdefault('fuel', 'Any')
    params.setdefault('transmission', 'Any')
    params.setdefault('segment', 'Any')
    params.setdefault('brand', 'Any')
    params.setdefault('seating', 'Any')
    params.setdefault('feature_flag', 'Any')
    params.setdefault('priority', 'balanced')

    return params


# ─────────────────────────── Routes ───────────────────────────

@app.route('/')
def index():
    """Render main page with filter options."""
    return render_template('index.html',
                           brands=metadata['brands'],
                           segments=metadata['segments'],
                           fuels=metadata['fuels'],
                           transmissions=metadata['transmissions'],
                           seating_options=metadata['seating_options'],
                           price_range=metadata['price_range'],
                           mileage_range=metadata['mileage_range'],
                           safety_range=metadata['safety_range'],
                           power_range=metadata['power_range'],
                           boot_range=metadata['boot_range'],
                           logged_in='user_id' in session,
                           username=session.get('username', ''))


@app.route('/recommend', methods=['POST'])
def recommend():
    """Generate car recommendations based on user filters."""
    try:
        params = request.form.to_dict()

        if params.get('budget_min') and params.get('budget_max'):
            bmin = float(params['budget_min'])
            bmax = float(params['budget_max'])
            if bmin > bmax:
                return render_template('result.html', cars=[], error="Minimum budget cannot exceed maximum budget.", params=params)
            if bmin < 0 or bmax < 0:
                return render_template('result.html', cars=[], error="Budget values must be positive.", params=params)

        results = get_recommendations(params, top_n=5)

        if not results:
            return render_template('result.html', cars=[], error="No cars found matching your criteria. Try adjusting your filters.", params=params)

        session['last_recommendations'] = results
        session['last_params'] = params

        # Save to history if logged in
        if 'user_id' in session:
            try:
                conn = sqlite3.connect(DB_PATH)
                c = conn.cursor()
                c.execute('INSERT INTO history (user_id, params, results) VALUES (?, ?, ?)',
                         (session['user_id'], json.dumps(params), json.dumps(results)))
                conn.commit()
                conn.close()
            except Exception:
                pass

        return render_template('result.html', cars=results, error=None, params=params)

    except Exception as e:
        return render_template('result.html', cars=[], error=f"An error occurred: {str(e)}", params={})


@app.route('/nlp-search', methods=['POST'])
def nlp_search():
    """Parse natural language query and return recommendations."""
    try:
        query = request.form.get('nlp_query', '')
        if not query.strip():
            return render_template('result.html', cars=[], error="Please enter a search query.", params={})

        params = parse_nlp_query(query)
        results = get_recommendations(params, top_n=5)

        if not results:
            return render_template('result.html', cars=[], error=f"No cars found for: '{query}'. Try different keywords.", params=params)

        session['last_recommendations'] = results
        session['last_params'] = params
        params['nlp_query'] = query

        return render_template('result.html', cars=results, error=None, params=params)

    except Exception as e:
        return render_template('result.html', cars=[], error=f"Error: {str(e)}", params={})


@app.route('/compare', methods=['POST'])
def compare():
    """Compare two cars side by side."""
    try:
        data = request.get_json()
        car1_name = data.get('car1', '')
        car2_name = data.get('car2', '')
        car1 = df[df['car_name'] == car1_name]
        car2 = df[df['car_name'] == car2_name]

        if car1.empty or car2.empty:
            return jsonify({'error': 'One or both cars not found'}), 404

        def car_to_dict(car_row):
            c = car_row.iloc[0]
            pros, cons = generate_pros_cons(c)
            return {
                'car_name': str(c['car_name']),
                'brand': str(c['brand']),
                'price_lakh': float(c['price_lakh']),
                'fuel': str(c['fuel']),
                'transmission': str(c['transmission']),
                'segment': str(c['segment']),
                'seating_capacity': int(c['seating_capacity']),
                'engine_cc': int(c['engine_cc']),
                'mileage': float(c['mileage']),
                'power_bhp': int(c['power_bhp']),
                'torque_nm': int(c['torque_nm']),
                'safety_rating': float(c['safety_rating']),
                'airbags': int(c['airbags']),
                'boot_space_l': int(c['boot_space_l']),
                'ground_clearance_mm': int(c['ground_clearance_mm']),
                'feature_flag': str(c['feature_flag']),
                'maintenance_cost_year': int(c['maintenance_cost_year']),
                'pros': pros,
                'cons': cons,
                'website': BRAND_WEBSITES.get(str(c['brand']), '#'),
                # Radar chart data (normalized 0-100)
                'radar': {
                    'Mileage': round(float(c['mileage']) / df['mileage'].max() * 100, 1),
                    'Safety': round(float(c['safety_rating']) / 5 * 100, 1),
                    'Power': round(float(c['power_bhp']) / df['power_bhp'].max() * 100, 1),
                    'Space': round(float(c['boot_space_l']) / df['boot_space_l'].max() * 100, 1),
                    'Economy': round((1 - float(c['maintenance_cost_year']) / df['maintenance_cost_year'].max()) * 100, 1),
                    'Features': 90 if c['feature_flag'] == 'Yes' else 40
                }
            }

        return jsonify({
            'car1': car_to_dict(car1),
            'car2': car_to_dict(car2)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/similar/<int:car_idx>')
def similar_cars(car_idx):
    """Get similar cars from the same K-Means cluster."""
    try:
        if kmeans is None or car_idx >= len(df):
            return jsonify({'error': 'Clustering not available'}), 400

        car = df.iloc[car_idx]
        cluster_id = int(car['cluster'])
        cluster_cars = df[df['cluster'] == cluster_id]
        cluster_cars = cluster_cars[cluster_cars.index != car_idx].head(4)

        similar = []
        for _, c in cluster_cars.iterrows():
            similar.append({
                'car_name': str(c['car_name']),
                'brand': str(c['brand']),
                'price_lakh': float(c['price_lakh']),
                'mileage': float(c['mileage']),
                'safety_rating': float(c['safety_rating']),
                'power_bhp': int(c['power_bhp']),
                'segment': str(c['segment'])
            })
        return jsonify({'similar': similar, 'cluster_id': cluster_id})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/predict-price', methods=['POST'])
def predict_price():
    """Predict fair price for given car specs."""
    try:
        data = request.get_json()
        features = []
        for col in RF_FEATURES:
            if col == 'feature_flag_encoded':
                features.append(1 if data.get('feature_flag', 'Yes') == 'Yes' else 0)
            else:
                features.append(float(data.get(col, df[col].median())))

        predicted = rf_model.predict([features])[0]
        return jsonify({
            'predicted_price': round(predicted, 2),
            'model_r2': round(metadata['r2_score'], 4)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/dashboard')
def dashboard():
    """Render data visualizations dashboard."""
    return render_template('dashboard.html',
                           metadata=metadata,
                           logged_in='user_id' in session,
                           username=session.get('username', ''))


@app.route('/api/chart-data')
def chart_data():
    """Return chart data as JSON for the dashboard."""
    return jsonify({
        'brand_avg': metadata.get('brand_avg', {}),
        'segment_avg': metadata.get('segment_avg', {}),
        'fuel_dist': metadata.get('fuel_dist', {}),
        'trans_dist': metadata.get('trans_dist', {}),
        'price_bins': metadata.get('price_bins', []),
        'price_bin_edges': metadata.get('price_bin_edges', []),
        'feature_importance': metadata.get('feature_importance', {}),
        'total_cars': int(metadata['dataset_shape'][0]),
        'r2_score': round(metadata['r2_score'], 4),
        'rmse': round(metadata['rmse'], 4)
    })


@app.route('/download-pdf')
def download_pdf():
    """Generate and download PDF of last recommendations."""
    try:
        results = session.get('last_recommendations', [])
        params = session.get('last_params', {})
        if not results:
            return "No recommendations to download. Please generate recommendations first.", 400

        pdf = FPDF()
        pdf.add_page()
        pdf.set_font('Helvetica', 'B', 20)
        pdf.cell(0, 15, 'Car Recommendation Report', ln=True, align='C')
        pdf.ln(5)
        pdf.set_font('Helvetica', 'B', 12)
        pdf.cell(0, 8, 'Search Criteria:', ln=True)
        pdf.set_font('Helvetica', '', 10)

        criteria_items = []
        if params.get('budget_min') or params.get('budget_max'):
            criteria_items.append(f"Budget: Rs.{params.get('budget_min', 'Any')}L - Rs.{params.get('budget_max', 'Any')}L")
        if params.get('fuel') and params['fuel'] != 'Any':
            criteria_items.append(f"Fuel: {params['fuel']}")
        if params.get('transmission') and params['transmission'] != 'Any':
            criteria_items.append(f"Transmission: {params['transmission']}")
        if params.get('segment') and params['segment'] != 'Any':
            criteria_items.append(f"Body Type: {params['segment']}")
        if params.get('brand') and params['brand'] != 'Any':
            criteria_items.append(f"Brand: {params['brand']}")
        if params.get('priority'):
            criteria_items.append(f"Priority: {params['priority'].capitalize()}")
        if params.get('nlp_query'):
            criteria_items.append(f"NLP Query: {params['nlp_query']}")
        for item in criteria_items:
            pdf.cell(0, 6, f"  - {item}", ln=True)
        pdf.ln(5)

        pdf.set_font('Helvetica', 'B', 14)
        pdf.cell(0, 10, 'Top 5 Recommended Cars', ln=True)
        pdf.ln(3)

        for car in results:
            pdf.set_font('Helvetica', 'B', 12)
            badge_text = f" [{', '.join(car['badges'])}]" if car['badges'] else ""
            pdf.cell(0, 8, f"#{car['rank']} {car['car_name']}{badge_text}", ln=True)
            pdf.set_font('Helvetica', '', 10)
            pdf.cell(0, 6, f"  Brand: {car['brand']}  |  Price: Rs.{car['price_lakh']}L  |  Score: {car['similarity_score']}%", ln=True)
            pdf.cell(0, 6, f"  Fuel: {car['fuel']}  |  Transmission: {car['transmission']}  |  Segment: {car['segment']}", ln=True)
            pdf.cell(0, 6, f"  Mileage: {car['mileage']} km/l  |  Power: {car['power_bhp']} BHP  |  Safety: {car['safety_rating']}/5", ln=True)
            pdf.cell(0, 6, f"  Price Verdict: {car.get('price_verdict', 'N/A')}  |  Predicted Fair Price: Rs.{car.get('predicted_price', 'N/A')}L", ln=True)
            pdf.set_font('Helvetica', 'I', 9)
            pdf.cell(0, 5, "  Pros: " + ", ".join(car['pros']), ln=True)
            pdf.cell(0, 5, "  Cons: " + ", ".join(car['cons']), ln=True)
            pdf.ln(4)

        pdf.set_font('Helvetica', 'I', 8)
        pdf.cell(0, 10, 'Generated by AutoGenius AI Car Recommendation System', ln=True, align='C')

        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.pdf')
        pdf.output(tmp.name)
        tmp.close()
        return send_file(tmp.name, as_attachment=True, download_name='car_recommendations.pdf', mimetype='application/pdf')
    except Exception as e:
        return f"Error generating PDF: {str(e)}", 500


@app.route('/download-excel')
def download_excel():
    """Download recommendations as Excel file."""
    try:
        results = session.get('last_recommendations', [])
        if not results:
            return "No recommendations to download.", 400

        excel_data = []
        for car in results:
            excel_data.append({
                'Rank': car['rank'],
                'Car Name': car['car_name'],
                'Brand': car['brand'],
                'Price (Lakh)': car['price_lakh'],
                'Predicted Price': car.get('predicted_price', ''),
                'Price Verdict': car.get('price_verdict', ''),
                'AI Match %': car['similarity_score'],
                'Fuel': car['fuel'],
                'Transmission': car['transmission'],
                'Segment': car['segment'],
                'Mileage (km/l)': car['mileage'],
                'Power (BHP)': car['power_bhp'],
                'Torque (Nm)': car['torque_nm'],
                'Engine (cc)': car['engine_cc'],
                'Safety Rating': car['safety_rating'],
                'Airbags': car['airbags'],
                'Boot Space (L)': car['boot_space_l'],
                'Ground Clearance': car['ground_clearance_mm'],
                'Seating': car['seating_capacity'],
                'Premium Features': car['feature_flag'],
                'Maintenance (Rs/yr)': car['maintenance_cost_year'],
                'Badges': ', '.join(car['badges']),
                'Pros': ' | '.join(car['pros']),
                'Cons': ' | '.join(car['cons'])
            })

        df_export = pd.DataFrame(excel_data)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.xlsx')
        df_export.to_excel(tmp.name, index=False, engine='openpyxl')
        tmp.close()
        return send_file(tmp.name, as_attachment=True, download_name='car_recommendations.xlsx',
                        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    except Exception as e:
        return f"Error generating Excel: {str(e)}", 500


@app.route('/car-names')
def car_names():
    """Return list of all car names for autocomplete."""
    names = df['car_name'].unique().tolist()
    return jsonify(names)


@app.route('/emi-calculate', methods=['POST'])
def emi_calculate():
    """Calculate EMI for a car loan."""
    try:
        data = request.get_json()
        principal = float(data.get('principal', 0)) * 100000  # Convert lakhs to rupees
        rate = float(data.get('rate', 8.5)) / 12 / 100  # Monthly rate
        tenure = int(data.get('tenure', 60))  # Months

        if rate == 0:
            emi = principal / tenure
        else:
            emi = principal * rate * (1 + rate) ** tenure / ((1 + rate) ** tenure - 1)

        total_payment = emi * tenure
        total_interest = total_payment - principal

        return jsonify({
            'emi': round(emi, 2),
            'total_payment': round(total_payment, 2),
            'total_interest': round(total_interest, 2),
            'principal': round(principal, 2)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ─────────────────────────── Auth Routes ───────────────────────────

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'GET':
        return render_template('auth.html', mode='signup')
    try:
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        if not username or not password:
            return render_template('auth.html', mode='signup', error='Username and password required')
        if len(password) < 4:
            return render_template('auth.html', mode='signup', error='Password must be at least 4 characters')

        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        try:
            c.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)',
                     (username, hash_password(password)))
            conn.commit()
            user_id = c.lastrowid
            session['user_id'] = user_id
            session['username'] = username
            conn.close()
            return redirect(url_for('index'))
        except sqlite3.IntegrityError:
            conn.close()
            return render_template('auth.html', mode='signup', error='Username already exists')
    except Exception as e:
        return render_template('auth.html', mode='signup', error=str(e))


@app.route('/login', methods=['GET', 'POST'])
def login_page():
    if request.method == 'GET':
        return render_template('auth.html', mode='login')
    try:
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('SELECT id, password_hash FROM users WHERE username = ?', (username,))
        user = c.fetchone()
        conn.close()

        if user and user[1] == hash_password(password):
            session['user_id'] = user[0]
            session['username'] = username
            return redirect(url_for('index'))
        else:
            return render_template('auth.html', mode='login', error='Invalid username or password')
    except Exception as e:
        return render_template('auth.html', mode='login', error=str(e))


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))


@app.route('/history')
def history():
    if 'user_id' not in session:
        return redirect(url_for('login_page'))
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('SELECT params, results, created_at FROM history WHERE user_id = ? ORDER BY created_at DESC LIMIT 20',
                 (session['user_id'],))
        rows = c.fetchall()
        conn.close()

        history_list = []
        for row in rows:
            history_list.append({
                'params': json.loads(row[0]),
                'results': json.loads(row[1]),
                'created_at': row[2]
            })
        return render_template('history.html', history=history_list,
                             logged_in=True, username=session.get('username', ''))
    except Exception as e:
        return render_template('history.html', history=[], error=str(e),
                             logged_in=True, username=session.get('username', ''))


# ─────────────────────────── Run ───────────────────────────
if __name__ == '__main__':
    print("\nAutoGenius Car Recommendation System is running!")
    print("   Open: http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
