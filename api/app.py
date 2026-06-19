from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
from pathlib import Path

app = FastAPI()

# Absolute path create karega
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"

print(f"Loading model from: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

class HouseData(BaseModel):
    Location: str
    Size: float
    Bedrooms: int
    Bathrooms: int
    Year_Built: int
    Condition: str
    Type: str
    Sold_Year: int
    Sold_Month: int

@app.get("/")
def home():
    return {"message": "House Price Prediction API"}

@app.post("/predict")
def predict(data: HouseData):

    property_age = data.Sold_Year - data.Year_Built

    input_data = pd.DataFrame({
        "Location": [data.Location],
        "Size": [data.Size],
        "Bedrooms": [data.Bedrooms],
        "Bathrooms": [data.Bathrooms],
        "Year Built": [data.Year_Built],
        "Condition": [data.Condition],
        "Type": [data.Type],
        "Sold_Year": [data.Sold_Year],
        "Sold_Month": [data.Sold_Month],
        "Property_Age": [property_age]
    })

    prediction = model.predict(input_data)[0]

    return {
        "Predicted Price": round(float(prediction), 2)
    }