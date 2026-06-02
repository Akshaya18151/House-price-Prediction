from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

# Load model
model = joblib.load("model/chennai_model.pkl")

# Load encoders
le_location = joblib.load("model/location_encoder.pkl")
le_status = joblib.load("model/status_encoder.pkl")
le_builder = joblib.load("model/builder_encoder.pkl")

# Load dataset
df = pd.read_csv("data/chennai_house_data.csv")

# Dropdown values
locations = sorted(df["location"].dropna().unique())
statuses = sorted(df["status"].dropna().unique())
builders = sorted(df["builder"].dropna().unique())

@app.route('/')
def home():

    return render_template(
        'index.html',
        locations=locations,
        statuses=statuses,
        builders=builders
    )

@app.route('/predict', methods=['POST'])
def predict():

    try:

        area = float(request.form['area'])
        bhk = int(request.form['bhk'])
        bathroom = int(request.form['bathroom'])
        age = int(request.form['age'])

        location = request.form['location']
        status = request.form['status']
        builder = request.form['builder']

        # Encode values
        location_encoded = le_location.transform([location])[0]
        status_encoded = le_status.transform([status])[0]
        builder_encoded = le_builder.transform([builder])[0]

        # Feature array
        features = np.array([[
            area,
            bhk,
            bathroom,
            age,
            location_encoded,
            status_encoded,
            builder_encoded
        ]])

        # Predict
        prediction = model.predict(features)

        return render_template(
            'index.html',
            locations=locations,
            statuses=statuses,
            builders=builders,
            prediction_text=f"Estimated House Price: ₹ {prediction[0]:,.2f} Lakhs"
        )

    except Exception as e:

        return render_template(
            'index.html',
            locations=locations,
            statuses=statuses,
            builders=builders,
            prediction_text=f"Error: {str(e)}"
        )

if __name__ == "__main__":
    app.run(debug=True)