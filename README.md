# 🏦 Credit Scoring Prediction App

A Machine Learning-based Credit Scoring Prediction App developed as part of the **CodeAlpha Machine Learning Internship**.

The application predicts whether a customer is a **Good** or **Bad** credit borrower based on personal and financial information.

---

## 📌 Features

- Creditworthiness prediction
- User-friendly Streamlit web interface
- Logistic Regression Machine Learning model
- Real-time prediction
- Confidence score for each prediction
- Model deployed using Streamlit Cloud

---

## 🛠 Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib

---

## 📂 Project Structure

```
CodeAlpha-Credit_Scoring_model/
│
├── app.py
├── save_model.py
├── credit_scoring.py
├── requirements.txt
├── credit_model.pkl
├── scaler.pkl
├── feature_columns.pkl
├── README.md
```

---

## 📊 Dataset

This project uses the **Credit Card Approval / Credit Scoring Dataset**.

Files:

- application_record.csv
- credit_record.csv

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/UmarJaved8/CodeAlpha-Credit_Scoring_model.git
```

Move into the project folder:

```bash
cd CodeAlpha-Credit_Scoring_model
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

---

## 📷 Application Preview

The application allows users to:

- Enter personal information
- Enter financial details
- Predict credit status
- View confidence score

---

## 📈 Machine Learning Model

Model Used:

- Logistic Regression

Data Preprocessing:

- Missing value handling
- Feature engineering
- One-hot encoding
- Feature scaling using StandardScaler

Evaluation Metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

---

## 🌐 Streamlit Deployment

The application is deployed using **Streamlit Community Cloud**.

---

## 👨‍💻 Author

**Umar Javed**

GitHub:
https://github.com/UmarJaved8

---

## 📄 License

This project is created for educational purposes as part of the **CodeAlpha Machine Learning Internship**.
