import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# Load dataset
data = pd.read_csv("data.csv")

# Inputs (features)
X = data[["rainfall", "humidity", "temp"]]

# Output (label)
y = data["risk"]

# Create model
model = DecisionTreeClassifier()

# Train model
model.fit(X, y)

print("Model trained successfully!")

# Test prediction
new_data = pd.DataFrame([[100, 75, 29]], columns=["rainfall", "humidity", "temp"])
prediction = model.predict(new_data)

print("Predicted Risk:", prediction[0])