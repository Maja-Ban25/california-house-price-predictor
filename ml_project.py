import pandas as pd
import numpy as np
import sklearn 

print("Pandas version:{pd.__version__}")
print(f"NumPy version: {np.__version__}")
print(f"Scikit-learn version: {sklearn.__version__}")
print("Setup successful!")

# Section 2: Loading and Exploring Your Dataset
from sklearn.datasets import fetch_california_housing

# Load the dataset
housing = fetch_california_housing(as_frame=True)
df = housing.frame

print(f"Dataset shape: {df.shape}")
print(f"Features: {list(housing.feature_names)}")
print("\nFirst few rows:")
print(df.head())

# Statistical summary
print(df.describe())

# Check for missing values
print(f"\nMissing values: {df.isnull().sum().sum()}")

# ============================================================
# Section 3: Train-Test Split
# ============================================================
from sklearn.model_selection import train_test_split

# Seperate features (X) from target (y)
X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']

# Split ino 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training samples: {X_train.shape[0]}")
print(f"Test samples: {X_test.shape}[0]")

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# How are house values distributed?
axes[0].hist(y_train, bins=50, color="steelblue")
axes[0].set_title("Distribution of median house values")
axes[0].set_xlabel("Median house value ($100,000s)")
axes[0].set_ylabel("Number of districts")

# How does income relate to house value?
axes[1].scatter(X_train["MedInc"], y_train, alpha=0.1, s=5)
axes[1].set_title("Median income vs median house value")
axes[1].set_xlabel("Median income ($10,000s)")
axes[1].set_ylabel("Median house value ($100,000s)")

plt.tight_layout()
plt.savefig("housing_charts.png", dpi=300)
plt.savefig("housing_prediction.png", dpi=300)
plt.show()

capped = (y_train >= 5.0).sum()
print(f"Districts at the $500,000 cap: {capped}")


# ============================================================
# Section 4: Building a Baseline Model
# ============================================================
from sklearn.linear_model import LinearRegression

# 1. Create the estimator
lin_reg = LinearRegression()

# 2. Fit it to the training data
lin_reg.fit(X_train, y_train)

# 3. Predict on data it has not seen
y_pred_lin = lin_reg.predict(X_test)

print("First five predictions vs actual values:")
for predicted, actual in zip(y_pred_lin[:5], y_test[:5]):
    print(f"Predicted: {predicted:.2f}   Actual: {actual:.2f}")

print("\nWhat the model learned:")
for feature, coef in zip(X_train.columns, lin_reg.coef_):
    print(f"{feature:>10}: {coef:+.4f}")



# ============================================================
# Section 5: Evaluating Your Model
# ============================================================

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor

def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{name}")
    print(f" MAE:{mae:.3f} (about ${mae * 100000:.0f})")
    print(f" RMSE: {rmse:.3f} (about ${rmse * 100000:,.0f})")
    print(f" R2: {r2:.3f}")



print("\nWhat the model learned:")
from sklearn.linear_model import LinearRegression
lin_reg = LinearRegression ()
lin_reg.fit(X_train,y_train)
for feature, coef in zip(X_train.columns, lin_reg.coef_):
    print(f"{feature:>10}: {coef:+4f}")



from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor


# A "model"  that always predicts the average house value
dummy = DummyRegressor(strategy="mean")
dummy.fit(X_train, y_train)

evaluate("Always predict the average", y_test, dummy.predict(X_test))
evaluate("Linear regression", y_test, y_pred_lin)


# ============================================================
# Section 6: Building a Pipeline
# ============================================================
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# KNN without scaling
knn = KNeighborsRegressor(n_neighbors=10)
knn.fit(X_train, y_train)
evaluate("KNN without scaling", y_test, knn.predict(X_test))

# KNN inside a pipeline that scales first
knn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", KNeighborsRegressor(n_neighbors=10)),
])
knn_pipeline.fit(X_train, y_train)
evaluate("KNN with scaling (pipeline)", y_test, knn_pipeline.predict(X_test))


lin_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression()),
])
lin_pipeline.fit(X_train, y_train)
evaluate("Linear regression (pipeline)", y_test, lin_pipeline.predict(X_test))

#=============================================================
# Section 7: Cross-Validation and Comparing Models
#=============================================================
from sklearn.model_selection import KFold, cross_val_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

models = {
    "Linear regression": lin_pipeline,
    "KNN (scaled)": knn_pipeline,
    "Decision tree": DecisionTreeRegressor(random_state=42),
    "Random forest": RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
}

kfold = KFold(n_splits=5, shuffle=True, random_state=42)

print("5-fold cross-validation RMSE (lower is better):")
for name, model in models.items():
    scores = cross_val_score(
        model, X_train, y_train,
        cv=kfold, scoring="neg_root_mean_squared_error"
    )
    rmse_scores = -scores
    print(f"{name:>18}: {rmse_scores.mean():.3f}  (+/- {rmse_scores.std():.3f})")

#=============================================================================
# Section 8: Spotting Overfitting and Underfitting
# ============================================================================    

tree = DecisionTreeRegressor(random_state=42)
tree.fit(X_train, y_train)

train_rmse = np.sqrt(mean_squared_error(y_train, tree.predict(X_train)))
print(f"Decision tree RMSE on its own training data: {train_rmse:.3f}")


from sklearn.model_selection import cross_validate

print("\nmax_depth | train RMSE | validation RMSE")
for depth in [2, 4, 6, 8, 10, 15, None]:
    results = cross_validate(
        DecisionTreeRegressor(max_depth=depth, random_state=42),
        X_train, y_train,
        cv=kfold, scoring="neg_root_mean_squared_error",
        return_train_score=True,
    )
    train = -results["train_score"].mean()
    valid = -results["test_score"].mean()
    print(f"{str(depth):>9} | {train:10.3f} | {valid:15.3f}")

#====================================================================
# Section 9: Final Model and Intertpreting the Results
#====================================================================

# Train the chosen model on the full training set
final_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
final_model.fit(X_train, y_train)

# Use the test set once, for the final score
evaluate("Final model: random forest (test set)", y_test, final_model.predict(X_test))


importances = pd.Series(
    final_model.feature_importances_, index=X_train.columns
).sort_values(ascending=False)

print("\nFeature importance:")
for feature, importance in importances.items():
    print(f"{feature:>10}: {importance:.3f}")

importances.sort_values().plot(kind="barh", color="steelblue")
plt.title("Which features drive the predictions?")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()


new_district = pd.DataFrame([{
    "MedInc": 5.0,       # median income of $50,000
    "HouseAge": 20.0,
    "AveRooms": 6.0,
    "AveBedrms": 1.0,
    "Population": 1200.0,
    "AveOccup": 3.0,
    "Latitude": 34.05,   # Los Angeles area
    "Longitude": -118.25,
}])

prediction = final_model.predict(new_district)[0]
print(f"\nPredicted median house value: ${prediction * 100000:,.0f}")