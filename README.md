# ❤️ Health Risk Prediction System  
A machine-learning powered web application that predicts a user’s **heart risk score** using clinical and lifestyle inputs.  
Built with **Flask**, **Scikit-Learn**, **HTML/CSS**, and a **Material-inspired interface**.

---

## 🚀 Features

### 🔹 Machine Learning Model
- Logistic Regression trained on a cleaned version of the Framingham Heart Study dataset.  
- Predicts **10-year heart disease risk probability**.  
- Uses key inputs:
  - Age, Gender  
  - Blood Pressure  
  - Cholesterol  
  - Glucose  
  - BMI (auto-calculated)  
  - Smoking  
  - Activity level  
  - Family history  
  - Optional advanced clinical parameters  

---

### 🔹 Smart Insights Engine
Provides rich contextual feedback:

- **Risk Drivers** — inputs pushing risk higher  
- **Protective Factors** — inputs lowering risk  
- **Personalized Lifestyle Suggestions**  
- **Profession-specific recommendations** (desk jobs, medical workers, fitness coaches, etc.)

---

### 🔹 Automatic Calculations
- BMI auto-computed from height & weight  
- Steps/day auto-translates into activity level with manual override  

---

### 🔹 Interactive UI
Material-UI styled interface:
- Clean dual-panel layout  
- Animated circular risk gauge  
- Color-coded risk category chip  
- Expandable "Advanced clinical inputs" section  
- High-visibility disclaimer badge  

---

## 🧠 Machine Learning Pipeline

The training pipeline:
- Loads `heart.csv`
- Encodes categorical fields  
- Standardizes numerical inputs  
- Handles class imbalance  
- Trains a Logistic Regression model  
- Saves output model as `health_risk_model.pkl`

**Model Path:**  
models/health_risk_model.pkl
**Training Script:**  
train_health_model.py
---
## 📁 Project Structure
📦 health-risk-predictor
├── app.py
├── train_health_model.py
├── heart.csv
├── models/
│   └── health_risk_model.pkl
├── templates/
│   └── index.html
├── static/
│   ├── style.css
│   └── script.js
├── README.md
└── requirements.txt
---

## 🖥️ How to Run Locally

### 1️⃣ Install dependencies
```bash
pip install -r requirements.txt```

### 2️⃣ Train the model
```bash
python train_health_model.py```

### 3️⃣ Start the Flask app
```bash 
python app.py```
### 4️⃣ Open in browser
```bash 
http://localhost:8000```


⸻

⚠️ Disclaimer

This application is a portfolio project built for educational purposes.
It is not a medical device and must not be used for diagnosis or treatment.

-----
##⚠️ Disclaimer
This application is a portfolio project built for educational purposes.
It is not a medical device and must not be used for diagnosis or treatment.
