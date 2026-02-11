# 🚗 Car Price Prediction System

This project predicts the selling price of used cars in India based on their specifications, usage history, and a custom-made description feature. It uses machine learning and natural language processing (NLP) to analyze both structured and unstructured data.

The final model is deployed as a Streamlit web application.

🔗 **Live App**: [https://secondhandcarpriceprediction.streamlit.app](https://second-hand-car-price-prediction-kyx9desnovk5u7ybapb35u.streamlit.app/)

---

## 📦 Required Packages

To run this project, install the following Python packages:

```bash
pip install pandas numpy scikit-learn xgboost streamlit matplotlib seaborn
```

Or install all dependencies using:

```bash
pip install -r requirements.txt
```

---

## 📊 Dataset Overview

- Source: Indian used car listings  
- Rows: 6,019  
- Columns: 14  
- Target: `Price` (in lakhs of INR)  
- Note: A custom `Description` column was manually created to enrich the dataset

---

## 🧼 Data Preprocessing

- Removed missing and invalid rows  
- Converted string-based numeric columns  
- Encoded categorical variables  
- Created `Car_Age` and `Description` features  
- Applied `CountVectorizer` to extract top tokens from text

---

## 🤖 Model Development

Models used:

- Linear, Lasso, Ridge, ElasticNet  
- Decision Tree, Random Forest, Gradient Boosting, AdaBoost  
- XGBoost, SVR, KNN, MLP Regressor

Evaluation metrics:

- MAE, RMSE, R² Score  
- 5-fold cross-validation

---

## 🔍 Hyperparameter Tuning

Used `GridSearchCV` to optimize:

- Random Forest: `n_estimators`, `max_depth`, `min_samples_split`  
- XGBoost: `learning_rate`, `n_estimators`, `max_depth`

---

## 🚀 Deployment

- Final model saved as `Best_Model.pkl`  
- Supporting files: `feature_columns.pkl`, `name_map.pkl`  
- Streamlit app built for real-time prediction  
- Dropdowns populated from actual dataset entries  
- App loads model and preprocessing pipeline automatically

---

## 🧪 Run Locally

```bash
git clone https://github.com/your-username/car-price-prediction.git
cd car-price-prediction
pip install -r requirements.txt
streamlit run app.py
```



## 📁 Project Structure

```
## 📁 Project Structure

```

## 📁 Project Structure

```
├── Best_Model.pkl             # Final trained machine learning model
├── Car_Price_Prediction.ipynb # Jupyter notebook for EDA and model development
├── Car_Price_Prediction.py    # Python script version of the project
├── dataset.csv                # Main dataset used for training and testing
├── feature_columns.pkl        # List of features expected by the model
├── name_map.pkl               # Mapping for dropdown selections in the app
├── requirements.txt           # Python dependencies for running the project
```
```
```

---

## 🤝 Contact

For questions or collaboration, feel free to reach out via GitHub or email.
