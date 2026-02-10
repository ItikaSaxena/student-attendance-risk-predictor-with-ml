from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load("ml/risk_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        attendance = float(request.form["attendance"])
        absents = int(request.form["absents"])
        semester = int(request.form["semester"])
        prev_marks = float(request.form["prev_marks"])

        X = np.array([[attendance, absents, semester, prev_marks]])
        pred = model.predict(X)[0]

        result = "High Risk ⚠️" if pred == 1 else "Low Risk ✅"
        return render_template("result.html", result=result)

    return render_template("predict.html")

if __name__ == "__main__":
    app.run(debug=True)
