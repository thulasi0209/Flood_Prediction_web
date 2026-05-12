from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import requests
import pickle
import folium
import os
import sys
import traceback

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# -----------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------
app = Flask(__name__)

MODEL_PATH   = "best_flood_model.pkl"
SCALER_PATH  = "scaler.pkl"
DATA_PATH    = "flood_data.csv"
WEATHER_KEY  = "d1a8b11e66424598b3a42504250611"

selected_features = ['Rainfall (mm)', 'Temperature (°C)', 'Humidity (%)', 'Wind Speed (km/h)']

# -----------------------------------------------------------------
# TRAIN / RE-TRAIN IF NEEDED
# -----------------------------------------------------------------
def train_and_save():
    print("\nTRAINING FRESH MODEL...")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} rows from {DATA_PATH}")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

    for col in df.select_dtypes(include='object').columns:
        if col != 'Flood Occurred (0/1)':
            df[col] = df[col].astype('category').cat.codes

    X = df[selected_features]
    y = df['Flood Occurred (0/1)']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    models = {
        'KNN'           : KNeighborsClassifier(n_neighbors=5),
        'LogisticReg'   : LogisticRegression(max_iter=1000, class_weight='balanced'),
        'DecisionTree'  : DecisionTreeClassifier(max_depth=12, class_weight='balanced'),
        'RandomForest'  : RandomForestClassifier(n_estimators=250, max_depth=15, class_weight='balanced'),
        'GradientBoost' : GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=5)
    }

    best_f1 = 0
    best_model = None
    best_name  = ""

    for name, m in models.items():
        m.fit(X_train_s, y_train)
        pred = m.predict(X_test_s)
        f1 = f1_score(y_test, pred, pos_label=1)
        print(f"  {name}: F1 = {f1:.3f}")
        if f1 > best_f1:
            best_f1, best_model, best_name = f1, m, name

    best_model.fit(scaler.fit_transform(X), y)

    pickle.dump(best_model, open(MODEL_PATH, 'wb'))
    pickle.dump(scaler,    open(SCALER_PATH, 'wb'))
    print(f"BEST MODEL: {best_name} (F1={best_f1:.3f}) → saved.\n")
    return best_model, scaler


# -----------------------------------------------------------------
# LOAD OR RE-TRAIN
# -----------------------------------------------------------------
print("\nInitializing model...")
try:
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model  = pickle.load(open(MODEL_PATH, 'rb'))
        scaler = pickle.load(open(SCALER_PATH, 'rb'))
        print("Loaded existing model and scaler.")
    else:
        raise FileNotFoundError("Pickle files missing")
except Exception as e:
    print(f"Failed to load model: {e}")
    print("Re-training from scratch...")
    model, scaler = train_and_save()


# -----------------------------------------------------------------
# WEATHER FETCH
# -----------------------------------------------------------------
def get_weather_data_place(place):
    url = f"http://api.weatherapi.com/v1/current.json?key={WEATHER_KEY}&q={place}"
    resp = requests.get(url, timeout=10)
    data = resp.json()
    if "error" in data:
        raise ValueError(data["error"]["message"])
    cur = data['current']
    loc = data['location']
    return (
        cur.get('precip_mm', 0),
        cur['temp_c'],
        cur['humidity'],
        cur['wind_kph'],
        loc['lat'],
        loc['lon']
    )


# -----------------------------------------------------------------
# ROUTES
# -----------------------------------------------------------------
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    raw_place = request.form['place'].strip()
    lat = request.form.get('lat')
    lon = request.form.get('lon')

    try:
        # --- GET LAT/LON ---
        if lat and lon:
            use_lat = float(lat)
            use_lon = float(lon)
            use_weather = True
        else:
            rain, temp, hum, wind, api_lat, api_lon = get_weather_data_place(raw_place)
            use_lat = api_lat
            use_lon = api_lon
            use_weather = True

        # --- GET WEATHER ---
        if use_weather:
            rain, temp, hum, wind, _, _ = get_weather_data_place(f"{use_lat},{use_lon}")

        # --- PREDICTION ---
        X_in = scaler.transform([[rain, temp, hum, wind]])
        prob = model.predict_proba(X_in)[0, 1]

        # --- REALISTIC RISK LEVELS ---
        if prob < 0.40:
            status = "LOW RISK"
            color = "green"
            tip = ""
        elif prob < 0.75:
            status = "MODERATE RISK"
            color = "orange"
            tip = "Keep valuables elevated. Monitor local news."
        elif prob < 0.90:
            status = "HIGH RISK"
            color = "red"
            tip = "Avoid low-lying areas. Prepare to move."
        else:
            status = "EXTREME RISK"
            color = "darkred"
            tip = "Evacuate if authorities advise. Do not wait."

        # --- DISPLAY NAME ---
        if raw_place.startswith("Lat ") or not raw_place:
            place_display = f"Lat {use_lat:.6f}, Lon {use_lon:.6f}"
        else:
            place_display = raw_place

        # --- MAP ---
        m = folium.Map(location=[use_lat, use_lon], zoom_start=15)
        folium.CircleMarker(
            location=[use_lat, use_lon],
            radius=12,
            color='black',
            fill=True,
            fill_color=color,
            fill_opacity=0.8,
            popup=f"<b>{place_display}</b><br><span style='color:{color}'>Risk: {status}</span><br>Prob: {prob:.1%}"
        ).add_to(m)

        return render_template(
            'result.html',
            place=place_display,
            lat=use_lat, lon=use_lon,
            rain=rain, temp=temp, hum=hum, wind=wind,
            flood_prob=prob,
            flood_status=status,
            color=color,
            tip=tip,
            map_html=m._repr_html_()
        )

    except Exception as e:
        tb = traceback.format_exc()
        print(f"\nPREDICT ERROR: {e}\n{tb}\n")
        return f"<pre>ERROR: {e}\n\n{tb}</pre>", 500


@app.route('/ping')
def ping():
    return jsonify({"status": "alive", "model": type(model).__name__})


# -----------------------------------------------------------------
# STARTUP
# -----------------------------------------------------------------
if __name__ == '__main__':
    print("\nSTARTING FLASK SERVER...")
    print("   Open: http://127.0.0.1:5000")
    print("   Ping: http://127.0.0.1:5000/ping\n")
    app.run(host='127.0.0.1', port=5000, debug=True, use_reloader=False)