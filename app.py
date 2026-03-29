from flask import Flask, request, jsonify
from ml_model import predict_risk

app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    
    rainfall = data["rainfall"]
    humidity = data["humidity"]
    temp = data["temp"]

    result = predict_risk(rainfall, humidity, temp)

    return jsonify({"risk": result})

if __name__ == "__main__":
    app.run(debug=True)