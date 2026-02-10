import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # .../ml
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "students.csv")

df = pd.read_csv(DATA_PATH)

X = df[["attendance_pct", "absents", "semester", "prev_marks"]]
y = df["risk"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)

MODEL_PATH = os.path.join(BASE_DIR, "risk_model.pkl")
joblib.dump(model, MODEL_PATH)

print("Model trained ✅")
print("Accuracy:", acc)
