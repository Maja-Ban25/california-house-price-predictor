# California House Price Predictor

Predicts median house values in California districts (`MedHouseVal`) using Python and `scikit-learn`.

## Dataset & Features
Loaded from `sklearn.datasets.fetch_california_housing` (20,640 rows, 8 input features + target):
- `MedInc`: Median income in block group
- `HouseAge`: Median house age in block group
- `AveRooms`: Average number of rooms per household
- `AveBedrms`: Average number of bedrooms per household
- `Population`: Block group population
- `AveOccup`: Average number of household members
- `Latitude`: Block group latitude
- `Longitude`: Block group longitude
- `MedHouseVal` (target): Median house value (in $100,000s)

## Data Exploration
- **Shape:** `(20640, 9)` (20,640 rows and 9 columns including the target)
- **Missing values:** `0` missing values across all columns
- **Statistical summary:** Generated via `df.describe()` in `ml_project.py`

## Skills & Tools Used
- **Python**, **Pandas**, and **NumPy** for data loading, exploration, and metrics
- **Scikit-learn** (`train_test_split`, `RandomForestRegressor`, and regression evaluation metrics)

## How to Run
1. Install dependencies:
```bash
pip install -r requirements.txt