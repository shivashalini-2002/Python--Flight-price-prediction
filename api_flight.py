import pickle
import pandas as pd
from flask import Flask, request, jsonify

app = Flask(__name__)

# Load pipeline once
with open(r"D:\data science ppt\classification_project\flight.pkl", "rb") as file:
    pipeline = pickle.load(file)

@app.get("/hi")
def hello():
    return {"message": "Hello World", "status": 200}

@app.post("/predict")
def predict():
    data = request.get_json()

    # Required fields
    required_fields = ['airline','flight','source_city','departure_time','stops',
                       'arrival_time','destination_city','class','duration','days_left']

    # Check missing fields
    missing_fields = [f for f in required_fields if data.get(f) is None]
    if missing_fields:
        return {"error": f"Missing fields: {missing_fields}", "status": 400}

    # Prepare input values (keep 'class' as key)
    input_data = [data[f] for f in required_fields]

    # **DataFrame columns must match pipeline exactly**
    df = pd.DataFrame([input_data], columns=required_fields)

    try:
        # Predict
        prediction = pipeline.predict(df)
        return {"prediction": float(prediction[0]), "status": 200}
    except Exception as e:
        # Return full error if prediction fails
        return {"error": str(e), "status": 500}

if __name__ == "__main__":
    app.run(debug=True)





