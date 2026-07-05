import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import seaborn as sns
import matplotlib.pyplot as plt

print("="*50)
print("CREDIT SCORING MODEL - TASK 1")
print("="*50)

# --- 1. LOAD YOUR FILES ---
print("\n📂 Loading your files...")
application = pd.read_csv('application_record.csv')
credit = pd.read_csv('credit_record.csv')

print(f"Application records: {application.shape}")
print(f"Credit records: {credit.shape}")

# --- 2. CREATE TARGET VARIABLE ---
# STATUS: 0 = good (paid), 1-5 = bad (overdue), C = closed, X = no loan
# We define target = 1 (good) if client NEVER had status 1,2,3,4,5
# target = 0 (bad) if client had at least ONE overdue status

bad_statuses = ['1', '2', '3', '4', '5']
bad_clients = credit[credit['STATUS'].isin(bad_statuses)]['ID'].unique()
print(f"Number of bad clients: {len(bad_clients)}")

# Create target column in application
application['TARGET'] = 1  # default = good
application.loc[application['ID'].isin(bad_clients), 'TARGET'] = 0  # mark bad

print(f"Good clients: {application['TARGET'].sum()}")
print(f"Bad clients: {len(application) - application['TARGET'].sum()}")

# --- 3. FEATURE ENGINEERING ---
df = application.copy()

# Convert age from days to years
df['AGE'] = df['DAYS_BIRTH'] / -365

# Convert income to monthly
df['INCOME_PER_MONTH'] = df['AMT_INCOME_TOTAL'] / 12

# Children total
df['CHILDREN_TOTAL'] = df['CNT_CHILDREN'] + df['CNT_FAM_MEMBERS']

# Drop unnecessary columns
df = df.drop(['ID', 'DAYS_BIRTH', 'AMT_INCOME_TOTAL', 'CNT_CHILDREN', 'CNT_FAM_MEMBERS'], axis=1)

# --- 4. HANDLE CATEGORICAL DATA ---
categorical_cols = ['CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 
                    'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS', 
                    'NAME_HOUSING_TYPE', 'OCCUPATION_TYPE']

# Fill missing values in OCCUPATION_TYPE
df['OCCUPATION_TYPE'] = df['OCCUPATION_TYPE'].fillna('Unknown')

# One-hot encode categorical columns
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# --- 5. SEPARATE FEATURES AND TARGET ---
X = df.drop('TARGET', axis=1)
y = df['TARGET']

# --- 6. TRAIN-TEST SPLIT ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
print(f"\nTraining samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# --- 7. SCALE FEATURES ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 8. TRAIN MODELS ---
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}
print("\n🔄 Training models...")

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    results[name] = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_proba)
    }
    print(f"✅ {name} done")

# --- 9. DISPLAY RESULTS ---
print("\n" + "="*50)
print("MODEL PERFORMANCE COMPARISON")
print("="*50)
results_df = pd.DataFrame(results).T.round(4)
print(results_df)

# --- 10. SAVE HEATMAP ---
plt.figure(figsize=(10, 6))
sns.heatmap(results_df, annot=True, cmap='coolwarm', fmt='.4f')
plt.title('Model Performance Comparison - Credit Scoring')
plt.tight_layout()
plt.savefig('model_performance.png')
print("\n✅ Heatmap saved as 'model_performance.png'")

print("\n🎉 Task 1 Complete! Check 'model_performance.png' in your folder.")