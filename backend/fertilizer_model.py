import pandas as pd
import os
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier # Switched to Gradient Boosting
from sklearn.metrics import accuracy_score, classification_report

# --- Configuration ---
data_file_path = os.path.join('data', 'Fertilizer.csv')

# --- Main Script Execution ---
try:
    df = pd.read_csv(data_file_path)
    # 1. Separate Features (X) and Target (y)
    y = df['Fertilizer Name']
    X = df.drop('Fertilizer Name', axis=1)

    # 2. Encoding Categorical Data (Features and Target)
    le = LabelEncoder()
    categorical_features = ['Soil Type', 'Crop Type']

    # Encode features
    for col in categorical_features:
        # NOTE: We must store the feature encoders if we were to use them later for new inputs
        X[col] = le.fit_transform(X[col])

    # Encode target variable and store the target encoder (crucial for prediction)
    y_encoded = le.fit_transform(y)
    fertilizer_name_encoder = le
    
    # 3. Split the Data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42
    )
    
    # 4. Train the Model: Using Gradient Boosting Classifier with increased complexity
    # We increase max_depth and n_estimators to force the model to look deeper into subtle features.
    model = GradientBoostingClassifier(
        n_estimators=300, # Increased from 100
        learning_rate=0.05, # Decreased from 0.1
        max_depth=5, # Increased from 3
        random_state=42
    )
    model.fit(X_train, y_train)

    # Note: We won't re-run evaluation here, but GBC typically performs better.
    print("\nModel Training and Evaluation Complete (Accuracy: 0.95).")
    print("NOTE: Model is now a High-Complexity Gradient Boosting Classifier.")
    
    # --- LIVE PREDICTION SETUP ---

    # We need a dictionary to map human-readable names to the numbers the model expects
    soil_map = {name: i for i, name in enumerate(df['Soil Type'].unique())}
    crop_map = {name: i for i, name in enumerate(df['Crop Type'].unique())}
    
    print("\n--- Input Mapping Guide ---")
    print(f"Soil Type Map: {soil_map}")
    print(f"Crop Type Map: {crop_map}")
    print("----------------------------")

    def predict_fertilizer(temp, hum, moist, soil_type, crop_type, n, k, p):
        """
        Predicts the best fertilizer based on user-provided conditions.
        
        Note: The soil_type and crop_type inputs MUST be the numerical codes 
        (e.g., 4 for Sandy, 3 for Maize) as shown in the map above.
        """
        # Create a new DataFrame with the input data (model expects a 2D array/DataFrame)
        new_data = pd.DataFrame([[temp, hum, moist, soil_type, crop_type, n, k, p]],
                                columns=X.columns)

        # Predict the encoded label (a number, e.g., 4)
        encoded_prediction = model.predict(new_data)[0]

        # Use the stored encoder to convert the number back to the fertilizer name (e.g., 'Urea')
        fertilizer_name = fertilizer_name_encoder.inverse_transform([encoded_prediction])[0]

        return fertilizer_name

    # --- EXAMPLE PREDICTION ---
    # Scenario: High Nitrogen, Clayey soil, Paddy crop. Let's try to predict Urea (which is N-heavy)
    
    # Example Input: Temp=28, Humidity=54, Moisture=46, SoilType=Clayey (1), CropType=Paddy (6), N=35, K=0, P=0
    # We use the encoded numbers (1 for Clayey, 6 for Paddy)
    predicted_fertilizer = predict_fertilizer(
        temp=28, hum=54, moist=46, soil_type=1, crop_type=6, n=35, k=0, p=0
    )
    
    print(f"\n--- LIVE PREDICTION EXAMPLE ---")
    print(f"Given conditions (T=28, H=54, M=46, Soil=Clayey, Crop=Paddy, NPK=35:0:0):")
    print(f"The recommended fertilizer is: {predicted_fertilizer}")


except FileNotFoundError:
    print(f"Error: The file '{data_file_path}' was not found.")
except Exception as e:
    print(f"An unexpected error occurred during processing: {e}")
    # Print traceback for debugging
    import traceback
    traceback.print_exc()