import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# LOAD DATASET
df = pd.read_csv("data/diabetes.csv")

# FEATURES AND LABEL
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# SCALING
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# MODEL
model = RandomForestClassifier()

model.fit(X_train, y_train)

# SAVE MODEL
pickle.dump(
    model,
    open("models/disease_prediction_model.pkl", "wb")
)

# SAVE SCALER
pickle.dump(
    scaler,
    open("models/scaler.pkl", "wb")
)

print("MODEL AND SCALER SAVED SUCCESSFULLY")
