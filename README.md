<div align="center">

# 🏠 Airbnb Price Predictor AI

### End-to-End Machine Learning App for Predicting Airbnb Listing Prices

<img src="https://img.shields.io/badge/Machine%20Learning-CatBoost-orange?style=for-the-badge">
<img src="https://img.shields.io/badge/Framework-Flask-blue?style=for-the-badge&logo=flask">
<img src="https://img.shields.io/badge/Deployment-Render-success?style=for-the-badge&logo=render">
<img src="https://img.shields.io/badge/Python-3.10+-yellow?style=for-the-badge&logo=python">

**🔗 Live Demo:** [https://airbnb-price-predictor-ai.onrender.com](https://airbnb-price-predictor-ai.onrender.com)

</div>

---

## 📌 Project Overview

**Airbnb Price Predictor AI** is an end-to-end machine learning application that predicts the expected nightly price of an Airbnb listing based on its property characteristics. It uses a trained **CatBoost Regression model** with an automated preprocessing pipeline, served through a Flask web interface.

Users can enter property details such as:

- Property type
- Room type
- Location
- Number of bedrooms
- Amenities
- Reviews
- Host information

...and receive an estimated Airbnb listing price instantly.

---

## ✨ Features

### 🤖 Machine Learning
- CatBoost Regression model
- Automated preprocessing pipeline
- Feature transformation
- Model serialization (`.pkl`)
- Real-time prediction API

### 📊 Exploratory Data Analysis
An interactive EDA dashboard covering:
- Price distribution analysis
- City-wise price comparison
- Room type analysis
- Property type distribution
- Correlation analysis
- Rating vs. price relationship

### 🌐 Web Application
Built with Flask, including:
- Modern, responsive UI
- Prediction form
- Result visualization
- EDA dashboard
- Project documentation page

---

## 🏗️ Project Architecture

```
Airbnb-Price-Predictor-Ai/
├── app.py
├── Artifacts/
│   ├── Model.pkl
│   └── Preprocessor.pkl
├── src/
│   └── Airbnb/
│       ├── components/
│       │   ├── Data_ingestion.py
│       │   ├── Data_transformation.py
│       │   ├── Model_trainer.py
│       │   └── EDA.py
│       └── pipelines/
│           ├── Training_pipeline.py
│           └── Prediction_Pipeline.py
├── templates/
│   ├── home.html
│   ├── predict.html
│   ├── eda.html
│   └── details.html
├── static/
│   ├── style.css
│   └── images/
├── screenshots/
├── requirements.txt
└── Procfile
```

---

## 🧠 Machine Learning Pipeline

```
Raw Dataset
    ↓
Data Cleaning
    ↓
Feature Engineering
    ↓
Data Transformation
    ↓
CatBoost Regression
    ↓
Model Evaluation
    ↓
Flask Deployment
    ↓
Real-Time Prediction
```

---

## 📈 Model Performance

| Model | Performance |
|---|---|
| CatBoost Regressor | R² Score: **0.71** |

CatBoost was selected because it performs exceptionally well on:
- Mixed numerical and categorical data
- Large tabular datasets
- Non-linear relationships

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Programming** | Python |
| **Machine Learning** | NumPy, Pandas, Scikit-learn, CatBoost, XGBoost |
| **Visualization** | Matplotlib, Seaborn |
| **Backend** | Flask |
| **Deployment** | Render |

---

## ⚙️ Installation

**1. Clone the repository**
```bash
git clone https://github.com/narsinhakolekar/Airbnb-Price-Predictor-Ai.git
```

**2. Move into the project directory**
```bash
cd Airbnb-Price-Predictor-Ai
```

**3. Create a virtual environment**
```bash
conda create -n airbnb python=3.10
```

**4. Activate the environment**
```bash
conda activate airbnb
```

**5. Install dependencies**
```bash
pip install -r requirements.txt
```

**6. Run the application**
```bash
python app.py
```

**7. Open in browser**
```
http://127.0.0.1:5000
```

---

## 📸 Application Preview

<div align="center">

### 🏠 Home Page
<img src="screenshots/home.png" width="800"/>

<br>

### 🔮 Prediction Page
<img src="screenshots/predict.png" width="800"/>

<br>

### 💰 Prediction Result
<img src="screenshots/result.png" width="800"/>

<br>

### 📊 EDA Dashboard
<img src="screenshots/eda.png" width="800"/>

<br>

### 📄 Project Details
<img src="screenshots/details.png" width="800"/>

</div>

---

## 🔮 Future Improvements

- [ ] Add deep learning–based price prediction
- [ ] Add interactive maps for listings
- [ ] Add SHAP model explainability
- [ ] Add user authentication
- [ ] Add cloud database integration
- [ ] Improve model accuracy further

---

## 👨‍💻 Author

**Narsinha Kolekar**
B.Tech Computer Science Engineering

- GitHub: [github.com/narsinhakolekar](https://github.com/narsinhakolekar)
- LinkedIn: *(add your LinkedIn here)*

---

<div align="center">

**⭐ If you found this project useful, consider giving it a star on GitHub!**

</div>
