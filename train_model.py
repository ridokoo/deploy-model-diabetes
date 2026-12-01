
import json
import pickle

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
FEATURES = ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"]

# 1. Load data (nilai asli, tidak di-scale, supaya cocok dengan input form web)
data = load_diabetes(scaled=False, as_frame=True)
X = data.frame[FEATURES]
y = data.frame["target"]
print(f"Jumlah data: {len(X)} baris, {X.shape[1]} fitur")

# 2. Bagi data latih dan data uji (80:20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

# 3. Bandingkan beberapa model dengan 5-fold cross validation
kandidat = {
    "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
    "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "Random Forest": RandomForestRegressor(
        n_estimators=300, min_samples_leaf=5, random_state=RANDOM_STATE
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=2, random_state=RANDOM_STATE
    ),
}

print("\nHasil 5-fold cross validation (R2):")
skor_cv = {}
for nama, model in kandidat.items():
    skor = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
    skor_cv[nama] = skor.mean()
    print(f"  {nama:<18} R2 = {skor.mean():.3f} (+/- {skor.std():.3f})")

# 4. Pilih model terbaik, latih ulang dengan seluruh data latih
nama_terbaik = max(skor_cv, key=skor_cv.get)
model = kandidat[nama_terbaik]
model.fit(X_train, y_train)

# 5. Evaluasi pada data uji
pred = model.predict(X_test)
r2 = r2_score(y_test, pred)
mae = mean_absolute_error(y_test, pred)
print(f"\nModel terpilih: {nama_terbaik}")
print(f"  R2 data uji  = {r2:.3f}")
print(f"  MAE data uji = {mae:.1f}")

# 6. Simpan model (pickle) + info model (json)
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

info = {
    "model": nama_terbaik,
    "r2_test": round(float(r2), 3),
    "mae_test": round(float(mae), 1),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "features": FEATURES,
    "target_min": float(np.min(y)),
    "target_max": float(np.max(y)),
}
with open("model_info.json", "w") as f:
    json.dump(info, f, indent=2)

print("\nModel disimpan ke model.pkl dan info ke model_info.json")
