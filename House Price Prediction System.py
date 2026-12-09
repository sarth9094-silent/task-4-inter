import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Create house dataset
data = {
    'Area': [800, 1000, 1200, 1500, 1800, 2000, 2200, 2500, 2800, 3000],
    'Bedrooms': [1, 2, 2, 3, 3, 3, 4, 4, 5, 5],
    'Bathrooms': [1, 1, 2, 2, 2, 3, 3, 4, 4, 5],
    'Price': [2000000, 2500000, 3200000, 4000000,
              4800000, 5500000, 6200000, 7500000,
              8500000, 9500000]
}

df = pd.DataFrame(data)

# Select features and target
X = df[['Area', 'Bedrooms', 'Bathrooms']]
y = df['Price']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate the model
y_pred = model.predict(X_test)
print("R2 Score:", round(r2_score(y_test, y_pred), 2))

# Take user input
print("\n--- House Price Prediction System ---")

area = float(input("Enter house area (sq. ft.): "))
bedrooms = int(input("Enter number of bedrooms: "))
bathrooms = int(input("Enter number of bathrooms: "))

# Predict house price
house = pd.DataFrame(
    [[area, bedrooms, bathrooms]],
    columns=['Area', 'Bedrooms', 'Bathrooms']
)

price = model.predict(house)[0]

print(f"\nPredicted House Price: ₹{price:,.2f}")