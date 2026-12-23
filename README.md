# ✈️ Airline Passenger Satisfaction Prediction

## 📌 Project Overview

This project focuses on predicting airline passenger satisfaction using Machine Learning techniques. It analyzes passenger demographics, travel information, flight delays, and service ratings to classify passengers into two categories:

- **Satisfied**
- **Neutral or Dissatisfied**

The project follows an end-to-end Machine Learning workflow, from data preprocessing and exploratory data analysis to model training, evaluation, hyperparameter tuning, and deployment using Streamlit.

## 🎯 Objectives

- Analyze factors influencing airline passenger satisfaction.
- Perform Exploratory Data Analysis (EDA).
- Handle missing values and engineer meaningful features.
- Build and compare multiple classification models.
- Improve model performance using hyperparameter tuning.
- Deploy the final trained model through a Streamlit web application.

## 📂 Project Structure

```text
Airline-Passenger-Satisfaction/
│
├── dataset/
│   └── airline_passenger_satisfaction.csv
│
├── models/
│   └── airline_satisfaction_model.pkl
│
├── notebooks/
│   └── airline_satisfaction.ipynb
│
├── app.py
├── requirements.txt
└── README.md
```

## 📊 Dataset Information

The dataset contains **129,880 passenger records** with information related to:

- Passenger demographics
- Customer type
- Type of travel
- Travel class
- Flight distance
- Departure and arrival delays
- Airline service ratings
- Passenger satisfaction

**Target Variable:** `Satisfaction`

The target variable contains two classes:
- Satisfied
- Neutral or Dissatisfied

## 🔍 Project Workflow

### 1. Problem Understanding
Defined the business problem and identified passenger satisfaction prediction as a binary classification task.

### 2. Data Collection and Understanding
Loaded the airline passenger dataset and explored its structure, features, data types, and target distribution.

### 3. Exploratory Data Analysis (EDA)
Performed data analysis and visualization to understand:
- Passenger satisfaction distribution
- Passenger demographics
- Flight delays
- Travel classes
- Service ratings
- Relationships between features and satisfaction

### 4. Data Cleaning and Feature Engineering
- Checked for missing values and duplicate records.
- Handled missing values through preprocessing pipelines.
- Created `Total Service Rating`.
- Created `Average Service Rating`.
- Created `Total Flight Delay`.
- Investigated outliers without automatically removing genuine flight delay values.

### 5. Feature Selection
Separated independent variables (`X`) and the target variable (`y`). Removed unnecessary columns such as passenger ID.

### 6. Train-Test Split
Split the dataset into training and testing sets using an 80:20 ratio with stratification.

### 7. Data Preprocessing
Used Scikit-learn pipelines to perform:
- Median imputation for numerical features.
- Standard scaling for numerical features.
- Most frequent imputation for categorical features.
- One-Hot Encoding for categorical features.

### 8. Model Building and Training
Implemented and trained the following classification algorithms:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting Classifier

### 9. Model Evaluation
Evaluated the models using:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score

### 10. Hyperparameter Tuning
Used `GridSearchCV` to optimize Random Forest hyperparameters and improve classification performance.

### 11. Best Model Selection
Selected the tuned Random Forest Classifier based on its overall evaluation performance.

### 12. Model Saving and Loading
Saved the final preprocessing and classification pipeline using Joblib and verified that the loaded model produced matching predictions.

### 13. Model Deployment
Developed an interactive Streamlit application that accepts passenger and flight information and predicts passenger satisfaction.

## 📈 Final Model Performance

The tuned Random Forest Classifier achieved the following results on the test dataset:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 96.23% |
| Precision | 97.00% |
| Recall | 94.25% |
| F1 Score | 95.60% |
| ROC-AUC | 99.42% |

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Data Manipulation:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Model Persistence:** Joblib
- **Web Application:** Streamlit
- **Development Environment:** Jupyter Notebook

## ⚙️ Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/HarikaNakka04/Airline-Passenger-Satisfaction-Prediction.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Airline-Passenger-Satisfaction-Prediction
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

```bash
streamlit run app.py
```

### Step 5: Make Predictions

Open the local URL displayed in your terminal, enter passenger and flight details, and click **Predict Satisfaction** to view the prediction and probability results.

## 💡 Key Learnings

- Understanding the end-to-end Machine Learning lifecycle.
- Performing EDA and feature engineering.
- Building preprocessing pipelines.
- Implementing and comparing classification algorithms.
- Evaluating classification models using multiple metrics.
- Applying hyperparameter tuning with GridSearchCV.
- Saving and loading trained ML pipelines.
- Deploying a Machine Learning model using Streamlit.

## 🚀 Future Improvements

- Experiment with additional classification algorithms.
- Perform more extensive feature selection and optimization.
- Improve the user interface and prediction experience.
- Deploy the application on a cloud platform.
- Monitor model performance with new passenger data.

## 👩‍💻 Author

**Harika Nakka**

GitHub: [HarikaNakka04](https://github.com/HarikaNakka04)

---

⭐ If you find this project useful, consider giving the repository a star!
