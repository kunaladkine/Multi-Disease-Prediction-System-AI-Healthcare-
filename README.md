
---

# 🏥 Multi Disease Prediction System

**AI-Powered Healthcare Web Application**

A professional **Machine Learning–based healthcare prediction system** built using **Python, Flask, and Tailwind CSS**.
The application predicts the risk of **multiple diseases** using real medical datasets and provides fast, user-friendly health risk assessments.

---

## 📌 Project Overview

Early disease detection plays a crucial role in preventive healthcare.
This project leverages **Machine Learning algorithms** trained on real-world medical datasets to predict the likelihood of multiple diseases based on user input.

The system is designed with a **clean, minimal UI**, making it suitable for:

* Academic projects
* Final year CSE submissions
* Portfolio & placement showcases

---

## 🎯 Objectives

* Predict health risks using Machine Learning
* Support multiple diseases in a single platform
* Provide accurate and fast predictions
* Use real, trusted medical datasets
* Deliver a clean and professional web interface

---

## 🧠 Diseases Covered

| Disease       | Dataset                       | Algorithm           |
| ------------- | ----------------------------- | ------------------- |
| Diabetes      | PIMA Indians Diabetes Dataset | Logistic Regression |
| Heart Disease | UCI Heart Disease Dataset     | Random Forest       |
| Liver Disease | Indian Liver Patient Dataset  | Decision Tree       |

---

## 🛠️ Technology Stack

### Backend

* Python 3.10+
* Flask
* Scikit-Learn
* Pandas
* NumPy
* Joblib

### Frontend

* HTML
* Tailwind CSS (clean white UI)

### Database

* File-based models (`.pkl`)
* Optional: SQLite / PostgreSQL (future enhancement)

---

## 📂 Project Structure

```
multi_disease_prediction/
│
├── datasets/
│   ├── diabetes.csv
│   ├── heart.csv
│   └── liver.csv
│
├── models/
│   ├── diabetes_model.pkl
│   ├── diabetes_scaler.pkl
│   ├── heart_model.pkl
│   └── liver_model.pkl
│
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── diabetes.html
│   ├── heart.html
│   ├── liver.html
│   └── result.html
│
├── app.py
├── train_models.py
├── requirements.txt
└── README.md
```

---

## 📊 Datasets Used

All datasets are sourced from **Kaggle / UCI Machine Learning Repository**, widely accepted in academic research.

* **Diabetes**: PIMA Indians Diabetes Dataset
* **Heart Disease**: UCI Heart Disease Dataset
* **Liver Disease**: Indian Liver Patient Dataset

These datasets contain real medical records and are suitable for supervised learning.

---

## ⚙️ Installation & Setup

### 1️⃣ Clone Repository

```bash
git clone https://github.com/kunaladkine/multi-disease-prediction.git
cd multi-disease-prediction
```

### 2️⃣ Create Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🧠 Train Machine Learning Models

Before running the application, train the models using real datasets:

```bash
python train_models.py
```

This will generate trained models inside the `models/` folder.

---

## ▶️ Run the Application

```bash
python app.py
```

Open your browser and visit:

```
http://127.0.0.1:5000
```

---

## 🧪 How It Works

1. User selects a disease
2. Enters medical parameters
3. Data is preprocessed and scaled
4. Trained ML model predicts disease risk
5. Result is displayed as **High Risk / Low Risk**

---

## 📈 Algorithms Used

* Logistic Regression
* Random Forest Classifier
* Decision Tree Classifier
* Feature Scaling (StandardScaler)

---

## ⚠️ Disclaimer

> This system is for **educational and research purposes only**.
> It is **not a replacement for professional medical diagnosis**.

---

