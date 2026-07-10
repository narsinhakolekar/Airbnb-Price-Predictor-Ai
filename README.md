# 🏠 Airbnb Price Predictor AI

<p align="center">

<img src="https://img.shields.io/badge/Machine%20Learning-CatBoost-orange">
<img src="https://img.shields.io/badge/Framework-Flask-blue">
<img src="https://img.shields.io/badge/Deployment-Render-success">
<img src="https://img.shields.io/badge/Python-3.10+-yellow">

</p>


## 🚀 Live Demo

<h3 align="center">

<a href="https://airbnb-price-predictor-ai.onrender.com">
🌐 Visit Airbnb Price Predictor AI
</a>

</h3>


---

# 📌 Project Overview

Airbnb Price Predictor AI is an end-to-end Machine Learning application that predicts the expected nightly price of an Airbnb listing based on property characteristics.

The project uses a trained **CatBoost Regression model** with automated preprocessing and a Flask web interface.

Users can enter property details such as:

- Property type
- Room type
- Location
- Number of bedrooms
- Amenities
- Reviews
- Host information

and receive an estimated Airbnb listing price instantly.

---

# ✨ Features


## 🤖 Machine Learning

✅ CatBoost Regression Model  
✅ Automated preprocessing pipeline  
✅ Feature transformation  
✅ Model serialization  
✅ Real-time prediction API  


## 📊 Exploratory Data Analysis

Interactive EDA dashboard including:

- Price distribution analysis
- City-wise price comparison
- Room type analysis
- Property type distribution
- Correlation analysis
- Rating vs price relationship


## 🌐 Web Application

Built using Flask:

- Modern responsive UI
- Prediction form
- Result visualization
- EDA dashboard
- Project documentation page


---

# 🏗️ Project Architecture

Airbnb-Price-Predictor-Ai

│
├── app.py
│
├── Artifacts
│ ├── Model.pkl
│ └── Preprocessor.pkl
│
├── src
│ └── Airbnb
│ ├── components
│ │ ├── Data_ingestion.py
│ │ ├── Data_transformation.py
│ │ ├── Model_trainer.py
│ │ └── EDA.py
│ │
│ └── pipelines
│ ├── Training_pipeline.py
│ └── Prediction_Pipeline.py
│
├── templates
│ ├── home.html
│ ├── predict.html
│ ├── eda.html
│ └── details.html
│
├── static
│ ├── style.css
│ └── images
│
├── requirements.txt
│
└── Procfile



---

# 🧠 Machine Learning Pipeline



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

Real Time Prediction


---

# 📈 Model Performance


| Model | Performance |
|------|-------------|
| CatBoost Regressor | R² Score: 0.71 |


CatBoost was selected because it performs exceptionally well on:

- Mixed numerical and categorical data
- Large tabular datasets
- Non-linear relationships


---

# 🛠️ Tech Stack


## Programming

- Python


## Machine Learning

- NumPy
- Pandas
- Scikit-learn
- CatBoost
- XGBoost


## Visualization

- Matplotlib
- Seaborn


## Backend

- Flask


## Deployment

- Render


---

# ⚙️ Installation


Clone repository:


```bash
git clone https://github.com/narsinhakolekar/Airbnb-Price-Predictor-Ai.git

Move into project:

cd Airbnb-Price-Predictor-Ai

Create environment:

conda create -n airbnb python=3.10

Activate:

conda activate airbnb

Install dependencies:

pip install -r requirements.txt

Run application:

python app.py

Open:

http://127.0.0.1:5000
# 📸 Application Preview


## 🏠 Home Page

![Home Page](screenshots/home.png)


---

## 🔮 Prediction Page

![Prediction Page](screenshots/predict.png)


---

## 💰 Prediction Result

![Prediction Result](screenshots/result.png)


---

## 📊 EDA Dashboard

![EDA Dashboard](screenshots/eda.png)


---

## 📄 Project Details

![Project Details](screenshots/details.png)


🔮 Future Improvements
Add deep learning based price prediction
Add interactive maps
Add SHAP model explainability
Add user authentication
Add cloud database integration
Improve model accuracy


👨‍💻 Author
Narsinha Kolekar

B.Tech Computer Science Engineering

GitHub:

https://github.com/narsinhakolekar

LinkedIn:

(Add your LinkedIn)