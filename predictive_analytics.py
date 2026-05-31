import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("data.csv")

# Select feature and target
X = df[['sqft_living']]
y = df['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
print("R2 Score:", r2_score(y_test, y_pred))

# Visualization
plt.scatter(X_test, y_test, label="Actual Prices")
plt.scatter(X_test, y_pred, label="Predicted Prices")
plt.xlabel("Square Feet")
plt.ylabel("Price")
plt.title("House Price Prediction")
plt.legend()
plt.show()

#R2 Score: 0.029065410341410414