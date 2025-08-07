import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# Load the original dataset
df = pd.read_csv("creditcard.csv")

# Select only 5 features and target
features = ['V1', 'V2', 'V3', 'V4', 'Amount']
X = df[features]
y = df['Class']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save the model
joblib.dump(model, "random_forest_fraud_model.pkl")
print("✅ Model trained and saved using only 5 features.")
