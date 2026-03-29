import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# Train once
data = pd.read_csv("data.csv")
X = data[["rainfall", "humidity", "temp"]]
y = data["risk"]

model = DecisionTreeClassifier()
model.fit(X, y)

# Prediction function
def predict_risk(rainfall, humidity, temp):
    new_data = pd.DataFrame([[rainfall, humidity, temp]], columns=["rainfall", "humidity", "temp"])
    prediction = model.predict(new_data)
    return prediction[0]