from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load saved models
reg_model = joblib.load("ml_model/regression_model.pkl")
clf_model = joblib.load("ml_model/classification_model.pkl")

# Define preprocessing function (same mapping used in training)
def preprocess_input(data):
    mapping = {
        'sex': {'M': 1, 'F': 0},
        'address': {'U': 1, 'R': 0},
        'famsize': {'GT3': 1, 'LE3': 0},
        'Pstatus': {'T': 1, 'A': 0},
        'schoolsup': {'yes': 1, 'no': 0},
        'famsup': {'yes': 1, 'no': 0},
        'paid': {'yes': 1, 'no': 0},
        'activities': {'yes': 1, 'no': 0},
        'nursery': {'yes': 1, 'no': 0},
        'higher': {'yes': 1, 'no': 0},
        'internet': {'yes': 1, 'no': 0},
        'romantic': {'yes': 1, 'no': 0},
        'Mjob': {'teacher': 0, 'health': 1, 'services': 2, 'at_home': 3, 'other': 4},
        'Fjob': {'teacher': 0, 'health': 1, 'services': 2, 'at_home': 3, 'other': 4},
        'reason': {'home': 0, 'reputation': 1, 'course': 2, 'other': 3},
        'guardian': {'mother': 0, 'father': 1, 'other': 2}
    }

    for col, map_dict in mapping.items():
        if col in data:
            data[col] = map_dict.get(data[col], 0)

    # Convert to numeric array in correct order
    df = pd.DataFrame([data])
    return df

@app.route('/')
def home():
    return render_template('home.html')

@app.route("/about")
def about():
    return render_template("about.html")

@app.route('/predict_form')
def predict_form():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get form inputs
    input_data = {key: request.form[key] for key in request.form.keys()}
    df = preprocess_input(input_data)

    # Predict using both models
    g3_pred = reg_model.predict(df)[0]
    pass_fail_pred = clf_model.predict(df)[0]
    pass_fail_text = "Pass" if pass_fail_pred == 1 else "Fail"

    return render_template('result.html',
                           g3=round(g3_pred),
                           status=pass_fail_text)


if __name__ == '__main__':
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
