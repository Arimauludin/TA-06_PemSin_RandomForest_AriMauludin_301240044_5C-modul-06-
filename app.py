from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Muat model dan daftar fitur yang sudah disimpan dari notebook
artifact = joblib.load('rf_heart_model.joblib')
model = artifact['model']
feature_names = artifact['features']

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    probability = None
    input_data = {}

    if request.method == 'POST':
        try:
            # Ambil semua input sesuai urutan fitur dataset UCI Heart Disease
            values = []
            for feat in feature_names:
                val = float(request.form.get(feat, 0))
                input_data[feat] = val
                values.append(val)

            df_input = pd.DataFrame([values], columns=feature_names)
            pred = model.predict(df_input)[0]
            prob = model.predict_proba(df_input)[0][1] * 100

            prediction = int(pred)
            probability = round(prob, 2)
        except Exception as e:
            prediction = f"Error: {str(e)}"

    return render_template(
        'index.html',
        prediction=prediction,
        probability=probability,
        input_data=input_data
    )

if __name__ == '__main__':
    app.run(debug=True)