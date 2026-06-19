import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

# Load dataset
df = pd.read_excel("../data/real_estate_data.xlsx")

# Drop unnecessary columns
df.drop(columns=["Property ID"], inplace=True)

# Convert date
df["Date Sold"] = pd.to_datetime(df["Date Sold"])

df["Sold_Year"] = df["Date Sold"].dt.year
df["Sold_Month"] = df["Date Sold"].dt.month

# Feature Engineering
df["Property_Age"] = df["Sold_Year"] - df["Year Built"]

# Drop original date
df.drop(columns=["Date Sold"], inplace=True)


# Remove rows where Price is missing
df = df.dropna(subset=["Price"])

# Features and target
X = df.drop(columns=["Price"])
y = df["Price"]

# Numerical and categorical columns
num_cols = [
    "Size",
    "Bedrooms",
    "Bathrooms",
    "Year Built",
    "Sold_Year",
    "Sold_Month",
    "Property_Age"
]

cat_cols = ["Location", "Condition", "Type"]

# Pipelines
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])

# Model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=20,
    random_state=42,
    n_jobs=-1
)

# Full pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train
pipeline.fit(X_train, y_train)

# Predictions
preds = pipeline.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Save model
joblib.dump(pipeline, "../models/best_model.pkl")

print("Model saved successfully")
