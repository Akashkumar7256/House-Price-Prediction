# 🏠 House Price Prediction System

A complete **Machine Learning project** that predicts house prices using a trained Random Forest model, served via a **FastAPI REST API**. Built with Scikit-learn, FastAPI, and Pandas — from data training to live predictions!

---

## ✨ Features

- 🧠 **ML Model** — Random Forest Regressor with 200 estimators
- ⚙️ **Feature Engineering** — Property Age, Date extraction, encoding
- 🔄 **Full Pipeline** — Preprocessing + Model in one Scikit-learn Pipeline
- 🚀 **FastAPI Backend** — REST API with `/predict` endpoint
- 📊 **Model Metrics** — MAE, RMSE, R² Score evaluation
- 📁 **Modular Code** — Separate files for training, prediction, and API
- 📖 **Auto API Docs** — Swagger UI built-in at `/docs`

---

## 🏗️ Project Structure

```
📦 House-Price-Prediction/
│
├── 📂 src/
│   ├── train.py          # Model training script
│   └── predict.py        # Sample prediction script
│
├── 📂 api/
│   └── app.py            # FastAPI application
│
├── 📂 data/
│   └── real_estate_data.xlsx   # Dataset (not committed to Git)
│
├── 📂 models/
│   └── best_model.pkl    # Trained model (not committed to Git)
│
├── requirements.txt      # Python dependencies
├── .gitignore            # Files excluded from Git
└── README.md             # Project documentation
```

---

## 🛠️ Tech Stack

| Technology | Purpose |
|-----------|---------|
| [Scikit-learn](https://scikit-learn.org/) | ML model & preprocessing pipeline |
| [FastAPI](https://fastapi.tiangolo.com/) | REST API framework |
| [Uvicorn](https://www.uvicorn.org/) | ASGI server for FastAPI |
| [Pandas](https://pandas.pydata.org/) | Data manipulation |
| [NumPy](https://numpy.org/) | Numerical computations |
| [Joblib](https://joblib.readthedocs.io/) | Model saving & loading |
| [OpenPyXL](https://openpyxl.readthedocs.io/) | Excel file reading |

---

## 📋 Input Features

| Feature | Type | Description |
|--------|------|-------------|
| `Location` | string | City/Area name (e.g. CityA) |
| `Size` | float | Property size in sq ft |
| `Bedrooms` | int | Number of bedrooms |
| `Bathrooms` | int | Number of bathrooms |
| `Year_Built` | int | Year the property was built |
| `Condition` | string | Property condition (Good/Fair/Poor) |
| `Type` | string | Property type (Single Family, etc.) |
| `Sold_Year` | int | Year of sale |
| `Sold_Month` | int | Month of sale (1-12) |

---

## 🧠 ML Pipeline

```
Raw Data (Excel)
     │
     ▼
┌─────────────────────────────┐
│     Feature Engineering     │
│  • Property_Age calculation │
│  • Date → Year, Month       │
│  • Drop unnecessary columns │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│       Preprocessor          │
│  Numerical Columns:         │
│  • SimpleImputer (median)   │
│  • StandardScaler           │
│                             │
│  Categorical Columns:       │
│  • SimpleImputer (frequent) │
│  • OneHotEncoder            │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│   RandomForestRegressor     │
│   n_estimators = 200        │
│   max_depth = 20            │
└────────────┬────────────────┘
             │
             ▼
      Predicted Price 💰
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Akashkumar7256/House-Price-Prediction.git
cd House-Price-Prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add Dataset

Place your dataset file in the `data/` folder:
```
data/real_estate_data.xlsx
```

---

## 🏋️ Train the Model

```bash
python src/train.py
```

Output:
```
MAE: 12345.67
RMSE: 18234.56
R2 Score: 0.92
Model saved successfully
```

Trained model saved at: `models/best_model.pkl`

---

## 🔍 Test Single Prediction

```bash
python src/predict.py
```

Output:
```
Predicted Price: 385000.0
```

---

## 🌐 Run the FastAPI Server

```bash
cd api
uvicorn app:app --reload
```

Server running at: **http://127.0.0.1:8000**

---

## 📖 API Endpoints

### `GET /`
Health check endpoint.

**Response:**
```json
{
  "message": "House Price Prediction API"
}
```

---

### `POST /predict`
Predict house price based on input features.

**Request Body:**
```json
{
  "Location": "CityA",
  "Size": 2500,
  "Bedrooms": 3,
  "Bathrooms": 2,
  "Year_Built": 2010,
  "Condition": "Good",
  "Type": "Single Family",
  "Sold_Year": 2024,
  "Sold_Month": 5
}
```

**Response:**
```json
{
  "Predicted Price": 385000.0
}
```

---

## 📊 API Documentation (Swagger UI)

FastAPI automatically generates interactive docs!

Open in browser: **http://127.0.0.1:8000/docs**

```
┌─────────────────────────────────────────┐
│  🟢 GET   /        Health Check         │
│  🔵 POST  /predict  Predict House Price │
└─────────────────────────────────────────┘
```

---

## 📈 Model Performance

| Metric | Description |
|--------|-------------|
| **MAE** | Mean Absolute Error — average prediction error |
| **RMSE** | Root Mean Squared Error — penalizes large errors |
| **R² Score** | Closer to 1.0 = better model fit |

---

## 🔧 Customization

### Try Different Models

In `train.py`, replace RandomForest with:

```python
from xgboost import XGBRegressor

model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=6,
    random_state=42
)
```

### Add More Features

```python
df["Price_Per_SqFt"] = df["Price"] / df["Size"]
df["Bath_Bed_Ratio"] = df["Bathrooms"] / df["Bedrooms"]
```

---

## 🤝 Contributing

Pull requests are welcome!

1. Fork the repo
2. Create your branch (`git checkout -b feature/new-feature`)
3. Commit your changes (`git commit -m 'Add new feature'`)
4. Push to the branch (`git push origin feature/new-feature`)
5. Open a Pull Request

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 👤 Author

**Akash Kumar**
GitHub: [@Akashkumar7256](https://github.com/Akashkumar7256)

---

> 🏠 *"From raw data to real predictions — ML made simple with FastAPI."*