# First we need to install the required libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
# To Load dataset
df = pd.read_csv(r"C:\Users\phani\OneDrive\Desktop\medical-insurance-prediction\insurance.csv")
# Display first 5 rows
print("First 5 rows:")
print(df.head())
print("--------------------------------------------------------------")
# Dataset information
print("\nDataset Info:")
print(df.info())
print("--------------------------------------------------------------")
# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())
print("--------------------------------------------------------------")
# Convert categorical columns to numerical
df = pd.get_dummies(df, drop_first=True)
print("--------------------------------------------------------------")
print("\nColumns after encoding:")
print(df.columns)
# Separate features and target
X = df.drop("charges", axis=1)
y = df["charges"]
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
# Create and train model
model = LinearRegression()
model.fit(X_train, y_train)
# Predict on test data
y_pred = model.predict(X_test)
print("--------------------------------------------------------------")
# Evaluate model
print("\nModel Evaluation")
print("MAE :", mean_absolute_error(y_test, y_pred))
print("MSE :", mean_squared_error(y_test, y_pred))
print("RMSE:", mean_squared_error(y_test, y_pred) ** 0.5)
print("R² Score:", r2_score(y_test, y_pred))
print("--------------------------------------------------------------")
# Print coefficients
print("\nCoefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature}: {coef:.2f}")
print("\nIntercept:", model.intercept_)
# Predict insurance cost for a new person
new_person = pd.DataFrame({
    'age': [55],
    'bmi': [35.0],
    'children': [3],
    'sex_male': [0],          # Female
    'smoker_yes': [1],        # Smoker
    'region_northwest': [0],
    'region_southeast': [0],
    'region_southwest': [1]
})
print("--------------------------------------------------------------")
prediction = model.predict(new_person)
print("\nPredicted Insurance Cost: $", round(prediction[0], 2))