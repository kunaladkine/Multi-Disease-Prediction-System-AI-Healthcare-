from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load models
diabetes_model = joblib.load("models/diabetes_model.pkl")
diabetes_scaler = joblib.load("models/diabetes_scaler.pkl")

heart_model = joblib.load("models/heart_model.pkl")
liver_model = joblib.load("models/liver_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

# -----------------------------
# DIABETES PREDICTION
# -----------------------------
@app.route("/diabetes", methods=["GET", "POST"])
def diabetes():
    if request.method == "POST":
        data = [
            float(request.form.get(field)) for field in [
                "Pregnancies","Glucose","BloodPressure","SkinThickness",
                "Insulin","BMI","DiabetesPedigreeFunction","Age"
            ]
        ]
        scaled_data = diabetes_scaler.transform([data])
        result = diabetes_model.predict(scaled_data)[0]
        return render_template("result.html", disease="Diabetes", result=result)

    return render_template("diabetes.html")

# -----------------------------
# HEART DISEASE PREDICTION
# -----------------------------
@app.route("/heart", methods=["GET", "POST"])
def heart():
    if request.method == "POST":
        data = [float(x) for x in request.form.values()]
        result = heart_model.predict([data])[0]
        return render_template("result.html", disease="Heart Disease", result=result)

    return render_template("heart.html")

# -----------------------------
# LIVER DISEASE PREDICTION
# -----------------------------
@app.route("/liver", methods=["GET", "POST"])
def liver():
    if request.method == "POST":
        data = [float(x) for x in request.form.values()]
        result = liver_model.predict([data])[0]
        return render_template("result.html", disease="Liver Disease", result=result)

    return render_template("liver.html")

if __name__ == "__main__":
    app.run(debug=True)
