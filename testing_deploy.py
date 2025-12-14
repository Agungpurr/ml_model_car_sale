from flask import Flask, request, jsonify
import joblib
import numpy as np

# Inisialisasi aplikasi Flask
app = Flask(__name__)

# Load model
joblib_model = joblib.load("gbr_model.joblib")

@app.route("/predict", methods=["POST"])
def predict():
    # Ambil data
    data = request.json["data"]

    data = np.array(data)

    data = data[:, :73]

    # Prediksi
    prediction = joblib_model.predict(data)

    return jsonify({
        "prediction": prediction.tolist()
    })

if __name__ == "__main__":
    app.run(debug=True)
