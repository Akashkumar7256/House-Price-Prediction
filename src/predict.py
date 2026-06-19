import joblib
import pandas as pd

model = joblib.load("../models/best_model.pkl")

sample_data = pd.DataFrame({
    "Location": ["CityA"],
    "Size": [2500],
    "Bedrooms": [3],
    "Bathrooms": [2],
    "Year Built": [2010],
    "Condition": ["Good"],
    "Type": ["Single Family"],
    "Sold_Year": [2024],
    "Sold_Month": [5],
    "Property_Age": [14]
})

prediction = model.predict(sample_data)

print("Predicted Price:", prediction[0])
