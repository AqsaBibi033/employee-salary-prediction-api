from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load('salary_model.pkl')

@app.route('/')
def home():
    return jsonify({
        "message": "Employee Salary Prediction API Running"
    })

@app.route('/predict', methods=['POST'])
def predict():

    data = request.json

    input_data = pd.DataFrame([{
        'experience': data['experience'],
        'education': data['education'],
        'job_role': data['job_role'],
        'hours_per_week': data['hours_per_week']
    }])

    prediction = model.predict(input_data)[0]

    return jsonify({
        "predicted_salary_category": prediction
    })

if __name__ == '__main__':
    app.run(debug=True)