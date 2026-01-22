# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
from flask import Flask, request, render_template
import joblib
import os

app = Flask(__name__)

# # Load trained model
# MODEL_PATH = r"D:\data sc prakash sir note\19-jan-student project imp\Desktop.pkl"
# model = joblib.load(MODEL_PATH)


model = joblib.load("Desktop.pkl")


# CSV file path
CSV_FILE = "smp_data_from_app.csv"

# Load existing CSV if available
if os.path.exists(CSV_FILE):
    df = pd.read_csv(CSV_FILE)
else:
    df = pd.DataFrame(columns=["Study Hours", "Predicted Output"])


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    global df

    try:
        # Read input from form
        study_hours = int(list(request.form.values())[0])

        # Validation
        if study_hours < 1 or study_hours > 24:
            return render_template(
                'index.html',
                prediction_text='Please enter valid study hours between 1 and 24.'
            )

        # Prediction
        prediction = round(float(model.predict([[study_hours]])[0]), 2)

        # Save to DataFrame
        new_row = {
            "Study Hours": study_hours,
            "Predicted Output": prediction
        }
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

        # Save to CSV
        df.to_csv(CSV_FILE, index=False)

        return render_template(
            'index.html',
            prediction_text=f'You will get [{prediction}%] marks if you study [{study_hours}] hours per day.'
        )

    except Exception as e:
        return render_template(
            'index.html',
            prediction_text=f'Error occurred: {str(e)}'
        )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)
