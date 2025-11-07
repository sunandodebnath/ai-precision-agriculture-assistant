from flask import Flask, request, jsonify
from flask_cors import CORS
import sys
import os

# Ensure the data directory exists and the model can find the CSV
# Assuming 'data' folder is next to server_backend in the parent directory in the structure:
# Fertilizer_Predictor_API/
# ├── server_backend/
# │   └── app.py
# └── data/
#     └── Fertilizer.csv

# Temporarily add the current directory to the path to import the model's prediction function
# NOTE: The fertilizer_model.py script will run its training code immediately upon import,
# which loads the model into memory.
try:
    from fertilizer_model import predict_fertilizer
    print("SUCCESS: Loaded predict_fertilizer function from fertilizer_model.py.")
except ImportError:
    print("ERROR: Could not import fertilizer_model.py. Ensure it is in the same directory.")
    sys.exit(1)
except Exception as e:
    print(f"ERROR during model loading: {e}")
    sys.exit(1)


app = Flask(__name__)
# Enable CORS for all routes (necessary for the frontend running in the browser to talk to the API)
CORS(app)


@app.route('/', methods=['GET'])
def home():
    """Simple health check route to confirm the server is running."""
    return jsonify({
        'status': 'API Running', 
        'message': 'This is the Fertilizer Prediction API. Use POST /predict to get a recommendation from the frontend.',
        'model': 'Gradient Boosting Classifier (High Complexity)'
    }), 200


@app.route('/predict', methods=['POST'])
def predict():
    """
    Handles POST requests to the /predict endpoint.
    Expects a JSON payload containing 8 fertilizer input parameters.
    """
    try:
        data = request.get_json()
        
        # 1. Extract and validate all input fields
        required_fields = ['temp', 'hum', 'moisture', 'soil_code', 'crop_code', 'nitrogen', 'potassium', 'phosphorous']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400

        # Cast all inputs to the correct numerical types expected by the prediction function
        temp = float(data['temp'])
        hum = float(data['hum'])
        moist = float(data['moisture'])
        
        # Note: soil_code and crop_code are already the required numerical integers 
        # sent directly from the frontend <select> element values.
        soil_code = int(data['soil_code']) 
        crop_code = int(data['crop_code'])
        
        n = int(data['nitrogen'])
        k = int(data['potassium'])
        p = int(data['phosphorous'])

        # 2. Call the production-grade Gradient Boosting prediction function
        recommended_fertilizer = predict_fertilizer(
            temp=temp,
            hum=hum,
            moist=moist,
            soil_type=soil_code,
            crop_type=crop_code,
            n=n, k=k, p=p
        )

        # 3. Return the result as a JSON response
        return jsonify({
            'success': True,
            'fertilizer_name': recommended_fertilizer,
            'details': 'Prediction based on Gradient Boosting Classifier.'
        }), 200

    except ValueError:
        return jsonify({'error': 'Invalid data type. Ensure all inputs are numeric.'}), 400
    except Exception as e:
        print(f"An error occurred during prediction: {e}")
        return jsonify({'error': 'Internal server error during prediction.'}), 500

if __name__ == '__main__':
    # Running on localhost port 5000, which is the URL the frontend will call.
    print("Flask App starting. Access the API at http://127.0.0.1:5000/predict")
    app.run(debug=True)