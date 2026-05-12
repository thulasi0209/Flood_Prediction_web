# train_model.py
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# -------------------------------------------------------------
# STEP 1: Load dataset
# -------------------------------------------------------------
df = pd.read_csv('flood_data.csv')

print("\n📊 Columns found in dataset:")
print(list(df.columns))

# Handle missing values (if any)
df = df.fillna(df.mean(numeric_only=True))

# -------------------------------------------------------------
# STEP 2: Match correct column names
# -------------------------------------------------------------
# Adjust these names exactly as per your CSV header
selected_features = ['Rainfall (mm)', 'Temperature (°C)', 'Humidity (%)', 'Wind Speed (km/h)']
target_column = 'Flood Occurred (0/1)'

# Verify all columns exist
missing = [col for col in selected_features + [target_column] if col not in df.columns]
if missing:
    raise KeyError(f"❌ Missing columns in CSV: {missing}")

# Split features and target
X = df[selected_features]
y = df[target_column]

# -------------------------------------------------------------
# STEP 3: Split and scale data
# -------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------------------------------------
# STEP 4: Train multiple models
# -------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM": SVC(probability=True, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name:20s} → Accuracy: {acc:.4f}")

# -------------------------------------------------------------
# STEP 5: Select and save the best model
# -------------------------------------------------------------
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

print(f"\n✅ Best model: {best_model_name} ({results[best_model_name]*100:.2f}% accuracy)")

# Save model and scaler
with open('best_flood_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("✅ Model and scaler saved successfully!")
