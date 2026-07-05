import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

print("=" * 50)
print("SAVING MODEL FOR STREAMLIT")
print("=" * 50)

# Load datasets
application = pd.read_csv("application_record.csv")
credit = pd.read_csv("credit_record.csv")

# Create target
bad_statuses = ['1', '2', '3', '4', '5']
bad_clients = credit[credit["STATUS"].isin(bad_statuses)]["ID"].unique()

application["TARGET"] = 1
application.loc[application["ID"].isin(bad_clients), "TARGET"] = 0

# Feature Engineering
df = application.copy()

df["AGE"] = df["DAYS_BIRTH"] / -365
df["INCOME_PER_MONTH"] = df["AMT_INCOME_TOTAL"] / 12
df["CHILDREN_TOTAL"] = df["CNT_CHILDREN"] + df["CNT_FAM_MEMBERS"]

df.drop(
    ["ID", "DAYS_BIRTH", "AMT_INCOME_TOTAL",
     "CNT_CHILDREN", "CNT_FAM_MEMBERS"],
    axis=1,
    inplace=True,
)

# Fill missing occupation
df["OCCUPATION_TYPE"] = df["OCCUPATION_TYPE"].fillna("Unknown")

categorical_cols = [
    "CODE_GENDER",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
]

df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

X = df.drop("TARGET", axis=1)
y = df["TARGET"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y,
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

print("Training Logistic Regression...")

model = LogisticRegression(
    max_iter=2000,
    random_state=42
)

model.fit(X_train_scaled, y_train)

print("Saving files...")

joblib.dump(model, "credit_model.pkl", compress=3)
joblib.dump(scaler, "scaler.pkl", compress=3)
joblib.dump(X.columns.tolist(), "feature_columns.pkl", compress=3)

print("Done!")
print("credit_model.pkl")
print("scaler.pkl")
print("feature_columns.pkl")