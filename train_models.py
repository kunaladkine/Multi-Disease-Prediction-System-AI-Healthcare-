import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

# -----------------------------
# 🩸 DIABETES MODEL
# -----------------------------
diabetes = pd.read_csv("datasets/diabetes.csv")

X_d = diabetes.drop("Outcome", axis=1)
y_d = diabetes["Outcome"]

X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(
    X_d, y_d, test_size=0.2, random_state=42
)

scaler_d = StandardScaler()
X_train_d = scaler_d.fit_transform(X_train_d)

diabetes_model = LogisticRegression(max_iter=1000)
diabetes_model.fit(X_train_d, y_train_d)

joblib.dump(diabetes_model, "models/diabetes_model.pkl")
joblib.dump(scaler_d, "models/diabetes_scaler.pkl")

print("✅ Diabetes model trained")

# -----------------------------
# ❤️ HEART DISEASE MODEL
# -----------------------------
heart = pd.read_csv("datasets/heart.csv")

X_h = heart.drop("target", axis=1)
y_h = heart["target"]

X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(
    X_h, y_h, test_size=0.2, random_state=42
)

heart_model = RandomForestClassifier(n_estimators=100)
heart_model.fit(X_train_h, y_train_h)

joblib.dump(heart_model, "models/heart_model.pkl")

print("✅ Heart disease model trained")

# -----------------------------
# 🧪 LIVER DISEASE MODEL
# -----------------------------
liver = pd.read_csv("datasets/liver.csv")

# Encode Gender
liver["Gender"] = liver["Gender"].map({"Male": 1, "Female": 0})

X_l = liver.drop("Dataset", axis=1)
y_l = liver["Dataset"].apply(lambda x: 1 if x == 1 else 0)

X_train_l, X_test_l, y_train_l, y_test_l = train_test_split(
    X_l, y_l, test_size=0.2, random_state=42
)

liver_model = DecisionTreeClassifier()
liver_model.fit(X_train_l, y_train_l)

joblib.dump(liver_model, "models/liver_model.pkl")

print("✅ Liver disease model trained")

print("\n🎉 ALL MODELS TRAINED SUCCESSFULLY")
