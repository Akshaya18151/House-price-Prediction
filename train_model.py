
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import joblib

# Load dataset
df = pd.read_csv("data/chennai_house_data.csv")

# Remove missing values
df = df.dropna()

# Encode categorical columns
le_location = LabelEncoder()
le_status = LabelEncoder()
le_builder = LabelEncoder()

df["location"] = le_location.fit_transform(df["location"])
df["status"] = le_status.fit_transform(df["status"])
df["builder"] = le_builder.fit_transform(df["builder"])

# Features
X = df[[
    "area",
    "bhk",
    "bathroom",
    "age",
    "location",
    "status",
    "builder"
]]

# Target
y = df["price"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
score = r2_score(y_test, predictions)

print("Model Accuracy:", score)

# Save model and encoders
joblib.dump(model, "model/chennai_model.pkl")
joblib.dump(le_location, "model/location_encoder.pkl")
joblib.dump(le_status, "model/status_encoder.pkl")
joblib.dump(le_builder, "model/builder_encoder.pkl")

print("Model Saved Successfully")