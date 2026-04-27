# model_pipeline.py

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# =========================
# 1. Carga y limpieza
# =========================
df = pd.read_excel('vehicles_us.xlsx')

# Limpieza básica
df['is_4wd'] = df['is_4wd'].fillna(0)

features = ['model_year', 'odometer', 'cylinders', 'is_4wd', 'days_listed']
df = df[features + ['price']].dropna()

X = df[features]
y = df['price']

# =========================
# 2. Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 3. Modelo base
# =========================
rf = RandomForestRegressor(random_state=42)

rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)

print("----- MODELO BASE -----")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2:", r2_score(y_test, y_pred))

# =========================
# 4. Tuning (GridSearch)
# =========================
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5]
}

grid = GridSearchCV(
    rf,
    param_grid,
    cv=3,
    scoring='r2',
    n_jobs=-1
)

grid.fit(X_train, y_train)

best_model = grid.best_estimator_

print("\n----- MEJOR MODELO -----")
print("Mejores parámetros:", grid.best_params_)

y_pred_best = best_model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, y_pred_best))
print("R2:", r2_score(y_test, y_pred_best))

# =========================
# 5. Importancia variables
# =========================
importances = pd.Series(
    best_model.feature_importances_,
    index=features
).sort_values(ascending=False)

print("\nImportancia de variables:")
print(importances)

# =========================
# 6. Guardar modelo
# =========================
joblib.dump(best_model, 'modelo_precio_autos.pkl')

print("\nModelo guardado como modelo_precio_autos.pkl")