# ==============================
# 1. IMPORT LIBRARIES
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import joblib

# ==============================
# 2. LOAD DATA
# ==============================

df = pd.read_csv("spotify_ml_output.csv")

# Clean column names
df.columns = df.columns.str.strip()

# Remove duplicates
df.drop_duplicates(inplace=True)

# Drop missing values
df.dropna(inplace=True)

# ==============================
# 3. FEATURE ENGINEERING
# ==============================

# Convert release date
df['album_release_date'] = pd.to_datetime(df['album_release_date'], errors='coerce')
df['release_year'] = df['album_release_date'].dt.year
df.dropna(inplace=True)

# Convert explicit to int
df['explicit'] = df['explicit'].astype(int)

# Encode album_type
le = LabelEncoder()
df['album_type_encoded'] = le.fit_transform(df['album_type'])

# Convert followers to numeric (if needed)
df['artist_followers'] = pd.to_numeric(df['artist_followers'], errors='coerce')

df.dropna(inplace=True)

# ==============================
# 4. DEFINE FEATURES & TARGET
# ==============================

features = [
    'artist_popularity',
    'artist_followers',
    'track_duration_min',
    'explicit',
    'release_year',
    'album_type_encoded'
]

X = df[features]
y_reg = df['track_popularity']

# ==============================
# 5. TRAIN TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

# ==============================
# 6. REGRESSION MODELS
# ==============================

# -------- Linear Regression --------
lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

print("LINEAR REGRESSION RESULTS")
print("R2 Score:", r2_score(y_test, y_pred_lr))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_lr)))
print("\n")

# -------- Random Forest Regressor --------
rf = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    max_depth=15
)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

print("RANDOM FOREST RESULTS")
print("R2 Score:", r2_score(y_test, y_pred_rf))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_rf)))
print("\n")

# ==============================
# 7. FEATURE IMPORTANCE
# ==============================

importance = pd.Series(rf.feature_importances_, index=features)
importance = importance.sort_values()

plt.figure(figsize=(8,6))
importance.plot(kind='barh')
plt.title("Feature Importance")
plt.show()

# ==============================
# 8. HYPERPARAMETER TUNING
# ==============================

param_grid = {
    'n_estimators': [200, 300],
    'max_depth': [10, 15, 20],
    'min_samples_split': [2, 5]
}

grid = GridSearchCV(
    RandomForestRegressor(random_state=42),
    param_grid,
    cv=3,
    n_jobs=-1
)

grid.fit(X_train, y_train)

best_model = grid.best_estimator_

print("BEST PARAMETERS:", grid.best_params_)

y_pred_best = best_model.predict(X_test)

print("TUNED MODEL R2:",
      r2_score(y_test, y_pred_best))

print("TUNED MODEL RMSE:",
      np.sqrt(mean_squared_error(y_test, y_pred_best)))

# ==============================
# 9. CLASSIFICATION MODEL
# ==============================

df['is_hit'] = df['track_popularity'].apply(lambda x: 1 if x >= 60 else 0)

y_clf = df['is_hit']

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X, y_clf, test_size=0.2, random_state=42
)

clf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    max_depth=15
)

clf.fit(X_train_c, y_train_c)

y_pred_clf = clf.predict(X_test_c)

print("\nCLASSIFICATION RESULTS")
print("Accuracy:", accuracy_score(y_test_c, y_pred_clf))
print("\nClassification Report:")
print(classification_report(y_test_c, y_pred_clf))

# Confusion Matrix
cm = confusion_matrix(y_test_c, y_pred_clf)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.show()

# ==============================
# 10. SAVE MODEL
# ==============================

joblib.dump(best_model, "spotify_popularity_model.pkl")
joblib.dump(clf, "spotify_hit_classifier.pkl")

# ==============================
# 11. EXPORT FINAL DATA WITH PREDICTIONS
# ==============================

df['predicted_popularity'] = best_model.predict(X)
df['predicted_hit'] = clf.predict(X)

df.to_csv("spotify_ml_output.csv", index=False)

print("\nProject Completed Successfully!")
