"""Pipeline experiment on SYNTHETIC data. These scores say nothing about real-world accuracy."""
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
# columns: duration, mean_motion, speed, object_count
normal = rng.normal([5, .05, .15, 1.5], [1.5, .015, .05, .6], (900, 4))
unusual = rng.normal([14, .12, .4, 4], [4, .04, .12, 1.2], (90, 4))
X = np.clip(np.vstack([normal, unusual]), 0, None)
y = np.r_[np.zeros(900), np.ones(90)]
Xtr, Xrest, ytr, yrest = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
Xval, Xte, yval, yte = train_test_split(Xrest, yrest, test_size=0.5, stratify=yrest, random_state=42)

def predict(m, data):
    return (m.predict(data) == -1).astype(int)

candidates = [IsolationForest(n_estimators=n, contamination=c, random_state=42).fit(Xtr)
              for n in (50, 100, 200) for c in (0.05, 0.1, 0.15)]
best = max(candidates, key=lambda m: f1_score(yval, predict(m, Xval)))
p = predict(best, Xte)
print("SYNTHETIC test set")
print("n_estimators", best.n_estimators, "contamination", best.contamination)
print("precision", round(precision_score(yte, p), 3), "recall", round(recall_score(yte, p), 3),
      "false positive rate", round(float(p[yte == 0].mean()), 3))
joblib.dump(best, "models/anomaly_synthetic.joblib")
