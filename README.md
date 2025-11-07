🌾 Precision Ag Assistant: Fertilizer Recommendation System

1. Project Overview

The Precision Ag Assistant is an intelligent web application designed to provide instantaneous fertilizer recommendations based on real-time field and soil conditions. This system utilizes a machine learning model, derived from historical agricultural data, to optimize nutrient application (NPK), saving costs and improving crop yields.

This project is delivered as a full-stack API application utilizing Python for the prediction engine and a modern HTML interface for the client.

2. Key Features

Production-Ready Model: Uses a high-complexity Gradient Boosting Classifier (scikit-learn) for reliable predictions and improved feature interaction.

API Driven: The frontend communicates with a scalable Flask API to retrieve recommendations.

Comprehensive Inputs: Factors in environmental data (Temperature, Humidity, Moisture), categorical data (Soil Type, Crop Type), and critical nutrient levels (Nitrogen, Potassium, Phosphorous).

Professional UI: Modern, clean, and responsive design using Tailwind CSS, suitable for both desktop and mobile use.

Model Transparency: Includes a guide within the UI detailing the numerical encoding used for Soil and Crop types.

3. Technology Stack

Component

Technology

Role

Backend API

Python, Flask, Flask-CORS

Creates the API server to handle requests.

Model

scikit-learn (Gradient Boosting)

The core prediction engine, tuned for feature sensitivity.

Data Handling

Pandas, NumPy

Used for data loading, encoding, and processing.

Frontend

HTML5, JavaScript, Tailwind CSS

Single-file application interface to collect data and display results.

4. Application Usage (index.html)

The frontend file (frontend/index.html) is the client interface. It automatically connects to the Python API running on http://127.0.0.1:5000.

Input Parameters

The user must provide the following eight data points:

Temperature (°C): Current ambient temperature.

Humidity (%): Current air humidity.

Moisture (%): Current soil moisture content.

Soil Type: Categorical selection (the UI sends the corresponding numerical code).

Crop Type: Categorical selection (the UI sends the corresponding numerical code).

Nitrogen (N): Measured soil Nitrogen level.

Potassium (K): Measured soil Potassium level.

Phosphorous (P): Measured soil Phosphorous level.

After entering all data, click "Get Fertilizer Recommendation" to view the result in the highlighted green panel.

5. Model Overview (server_backend/fertilizer_model.py)

This script handles the full machine learning pipeline. It is executed once when the Flask server starts, loading the trained Gradient Boosting Classifier into memory for fast predictions.

Key Functions

Training: Loads data/Fertilizer.csv, encodes categorical variables, and trains the model. The model is tuned with increased complexity (max_depth=5, n_estimators=300) to better capture interactions between Crop Type, Soil Type, and NPK levels.

predict_fertilizer(...): This is the function called by the Flask API (app.py). It takes the 8 numerical inputs and returns the final fertilizer name (e.g., 'Urea').

6. Setup and Deployment (Production API)

This guide provides the necessary steps for running the full-stack application.

6.1 Prerequisites

Ensure your system meets the following requirements:

Python 3.x installed.

The complete project folder structure (as shown in 6.2).

The raw data file: data/Fertilizer.csv must be present.

6.2 Project Structure (Crucial)

Your file system must match this structure for the paths in app.py and fertilizer_model.py to resolve correctly:

Precision_Ag_Assistant/
├── server_backend/
│   ├── app.py                      <-- Flask API Server
│   ├── fertilizer_model.py         <-- ML Model Logic
│   └── requirements.txt            <-- Python Dependencies
|
├── frontend/
│   └── index.html                  <-- Web Interface (Client)
|
└── data/
    └── Fertilizer.csv              <-- Raw Dataset


6.3 Environment Setup

Navigate to the Backend Folder: Open your terminal/command prompt and navigate into the server_backend directory:

cd Precision_Ag_Assistant/server_backend


Install Dependencies: Install all necessary Python packages (Flask, scikit-learn, etc.) using the provided requirements.txt file.

pip install -r requirements.txt


6.4 Running the Server

Execute the Flask Application: Run the app.py file to start the API server. Keep this terminal window open.

python app.py


Verify: The terminal should show a "SUCCESS" message confirming the model is loaded and the server is running on: http://127.0.0.1:5000.

6.5 Accessing the Frontend

Locate the Frontend File: Navigate back to the main project folder and locate the frontend/index.html file.

Open the Application: Double-click the index.html file to open it in any modern web browser.

Test: Fill out the form and click the button. The prediction will be handled by the running Python API.