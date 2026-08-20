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

df = pd.read_excel("../data/real_estate_data.xlsx")

df.drop(columns=["Property ID"], inplace=True)

df["Date Sold"] = pd.to_datetime(df["Date Sold"])

df["Sold_Year"] = df["Date Sold"].dt.year
df["Sold_Month"] = df["Date Sold"].dt.month

df["Property_Age"] = df["Sold_Year"] - df["Year Built"]

df.drop(columns=["Date Sold"], inplace=True)


df = df.dropna(subset=["Price"])

X = df.drop(columns=["Price"])
y = df["Price"]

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

model = RandomForestRegressor(
    n_estimators=30,
    max_depth=20,
    random_state=42,
    n_jobs=-1
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

pipeline.fit(X_train, y_train)

preds = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

joblib.dump(pipeline, "../models/best_model.pkl", compress=3)

print("Model saved successfully")
