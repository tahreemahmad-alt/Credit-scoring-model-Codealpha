import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

# Step 1: Random Names ki list banana
first_names = ["Ali", "Ahmad", "Fatima", "Ayesha", "Bilal", "Zainab", "Usman", "Hassan", "Sara", "Umar"]
last_names = ["Khan", "Ali", "Malik", "Sheikh", "Awan", "Butt", "Chaudhry", "Qureshi", "Raza", "Mirza"]

np.random.seed(42)
n_samples = 1000

# Random names generate karna har row ke liye
names = [f"{np.random.choice(first_names)} {np.random.choice(last_names)}" for _ in range(n_samples)]

income = np.random.normal(50000, 15000, n_samples)
debts = np.random.normal(15000, 5000, n_samples)
payment_history_score = np.random.randint(300, 850, n_samples) 

# Logic for target: 0 (Good), 1 (Default)
default_prob = 1 / (1 + np.exp(-((debts / income) * 4 - (payment_history_score / 150) + 2)))
default = (default_prob > 0.5).astype(int)

# DataFrame mein 'name' column shamil karna
df = pd.DataFrame({
    'name': names,
    'income': income,
    'debts': debts,
    'payment_history_score': payment_history_score,
    'default': default
})

print("Dataset ka shuruati data (Names ke sath):")
print(df.head(), "\n")

# Step 2: Feature Engineering (Debt-to-Income ratio banana)
df['debt_to_income_ratio'] = df['debts'] / df['income']

# Note: Model training ke liye 'name' aik text column hai, is liye X mein sirf numeric features rakhenge
X = df[['income', 'debts', 'payment_history_score', 'debt_to_income_ratio']]
y = df['default']

# Data ko Training aur Testing sets mein divide karna
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 4: Models Train aur Evaluate karna
models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

for name_model, model in models.items():
    print(f"================ {name_model} ================")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    roc_auc = roc_auc_score(y_test, y_prob)
    print(f"ROC-AUC Score: {roc_auc:.4f}\n")
