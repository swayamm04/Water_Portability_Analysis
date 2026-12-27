<h1 align="center">💧 Water Potability Analyzer</h1>

<p align="center">
  <img src="https://readme-typing-svg.herokuapp.com?lines=Machine+Learning+Water+Quality+Prediction;Random+Forest+Classifier;Data+Science+Project;Interactive+Streamlit+App&center=true&width=500&height=50">
</p>

---

## 🚀 Overview

**Water Potability Analyzer** is a machine learning-powered web application that predicts whether water is **safe for consumption** based on **9 key water quality parameters**.

The system uses a **Random Forest Classifier** along with data preprocessing and feature analysis to provide accurate predictions and actionable insights.

👉 Designed for real-world applications like:
- Water quality monitoring  
- Environmental analysis  
- Public health assessment  

---

## 🧠 Model Architecture

| Component | Details |
|----------|--------|
| Model | Random Forest Classifier |
| Features | 9 Water Quality Parameters |
| Preprocessing | Missing value imputation + StandardScaler |
| Optimization | GridSearchCV |
| Evaluation | Cross-validation + Accuracy Score |

---

## 🧪 Water Quality Parameters

- pH  
- Hardness  
- Total Solids  
- Chloramines  
- Sulfate  
- Conductivity  
- Organic Carbon  
- Trihalomethanes  
- Turbidity  

---

## 📊 Features of the Application

✔️ Manual parameter input for prediction  
✔️ Natural language-based water analysis  
✔️ Batch prediction using CSV upload  
✔️ Feature importance & RFE analysis  
✔️ Data visualization & insights dashboard  
✔️ Water Quality Index (WQI) categorization  
✔️ Interactive charts using Plotly  

---

## 📊 Dataset

- 📊 Real-world water quality dataset  
- 🧪 9 chemical parameters  
- 🏷️ Target: Potability (Safe / Unsafe)  
- 📌 Missing values handled using mean imputation  

---

## ⚙️ Tech Stack

| Layer | Technology |
|------|-----------|
| Frontend | Streamlit |
| Backend | Python |
| ML Libraries | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly, Matplotlib, Seaborn |
| Model Persistence | Pickle |

---

## 📱 Application Preview

### 🏠 Manual Input & Prediction
<p align="center">
  <img src="assets/1.png" width="800"/>
</p>

---

### 💬 Natural Language Analysis
<p align="center">
  <img src="assets/2.png" width="800"/>
</p>

---

### 📁 Batch Analysis (CSV Upload)
<p align="center">
  <img src="assets/3.png" width="800"/>
</p>

---

### 📊 Results & Recommendations
<p align="center">
  <img src="assets/5.png" width="800"/>
</p>

<p align="center">
  <img src="assets/4.png" width="800"/>
</p>

---

## 🔄 Working Flow

1. 📝 User inputs parameters / description / CSV  
2. ⚙️ Data preprocessing (scaling + cleaning)  
3. 🌲 Random Forest model predicts potability  
4. 📊 Probability and confidence score generated  
5. 📈 Results visualized using interactive charts  
6. 💡 Recommendations provided based on prediction  

---

## 📈 Model Training Highlights

- Compared multiple models (Logistic Regression, SVM, KNN, Decision Tree, Random Forest, etc.)  
- Selected **Random Forest** based on best performance  
- Applied **GridSearchCV for hyperparameter tuning**  
- Used **Stratified Train-Test Split** for balanced evaluation  
- Achieved strong classification performance  

📌 Training & model pipeline implemented → `water_potability.py`  

---

## ⚙️ Run Locally

```bash
git clone https://github.com/swayamm04/Water_Portability_Analysis.git
cd Water_Portability_Analysis
pip install -r requirements.txt
streamlit run app.py
```
