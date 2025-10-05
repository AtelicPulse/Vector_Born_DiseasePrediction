import pandas as pd
import numpy as np
import joblib

# -----------------------------
# Load trained model and encoder
# -----------------------------
grad_model_filename = 'gradient_boosting_model_20251005_1645.pkl'  # change filename if needed
model_pkg = joblib.load(grad_model_filename)
model = model_pkg['model']
label_encoder = model_pkg['label_encoder']

# -----------------------------
# Supporting data and mappings
# -----------------------------
season_map = {12: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 3, 7: 3, 8: 3, 9: 4, 10: 4, 11: 4}
major_cities = [
    (28.6139, 77.2090),  # Delhi
    (19.0760, 72.8777),  # Mumbai
    (13.0827, 80.2707)   # Chennai
]

# -----------------------------
# Create input DataFrame
# -----------------------------
def create_input_df(state, district, temp, precipitation, lai,
                    month, year, latitude=None, longitude=None):
    cases = 0
    deaths = 0

    if latitude is None: latitude = 20.0
    if longitude is None: longitude = 77.0

    input_data = pd.DataFrame({
        'mon': [month],
        'year': [year],
        'Temp': [temp],
        'preci': [precipitation],
        'LAI': [lai],
        'Cases': [cases],
        'Deaths': [deaths],
        'Latitude': [latitude],
        'Longitude': [longitude],
        'state_ut': [state],
        'district': [district],
        'season': [season_map.get(month, 1)],
        'quarter': [(month - 1) // 3 + 1],
        'is_monsoon': [1 if month in [6, 7, 8, 9] else 0],
        'is_summer': [1 if month in [3, 4, 5] else 0],
        'is_winter': [1 if month in [11, 12, 1, 2] else 0],
        'week_num': [1],
        'temp_risk': [3],
        'precip_risk': [3],
        'lai_risk': [3],
        'env_risk_score': [3],
        'dengue_risk_env': [((temp - 273.15) > 25) and (precipitation > 0.1) and (month in [6, 7, 8, 9])],
        'malaria_risk_env': [(precipitation > 0.05) and (lai > 10) and (month in [6, 7, 8, 9])],
        'cholera_risk_env': [((temp - 273.15) > 30) and (month in [3, 4, 5])],
        'min_dist_major_city': [min([np.sqrt((latitude - lat)**2 + (longitude - lon)**2)
                                     for lat, lon in major_cities])],
        'is_near_major_city': [0],
        'mortality_rate': [0],
        'high_mortality': [0]
    })
    input_data['is_near_major_city'] = (input_data['min_dist_major_city'] < 2.0).astype(int)
    return input_data

# -----------------------------
# Prediction Function
# -----------------------------
def predict_disease(input_df):
    pred_class = model.predict(input_df)[0]
    pred_proba = model.predict_proba(input_df)[0]
    predicted_disease = label_encoder.inverse_transform([pred_class])[0]

    disease_probabilities = {disease: prob for disease, prob in zip(label_encoder.classes_, pred_proba)}
    sorted_probs = sorted(disease_probabilities.items(), key=lambda x: x[1], reverse=True)

    risk_factors = []
    if input_df['dengue_risk_env'].iloc[0]: risk_factors.append("High Dengue risk conditions")
    if input_df['malaria_risk_env'].iloc[0]: risk_factors.append("High Malaria risk conditions")
    if input_df['cholera_risk_env'].iloc[0]: risk_factors.append("High Cholera risk conditions")
    if input_df['is_near_major_city'].iloc[0]: risk_factors.append("Near major urban center")

    return {
        'predicted_disease': predicted_disease,
        'confidence': max(pred_proba),
        'all_probabilities': sorted_probs,
        'risk_factors': risk_factors
    }

# -----------------------------
# Interactive Input Section
# -----------------------------
if __name__ == "__main__":
    print("=== Disease Prediction System ===")
    print("Enter the following details:\n")

    state = input("State: ")
    district = input("District: ")
    temp = float(input("Temperature (in Kelvin): "))
    precipitation = float(input("Precipitation (in mm or similar unit): "))
    lai = float(input("Leaf Area Index (LAI): "))
    month = int(input("Month (1-12): "))
    year = int(input("Year: "))
    latitude = float(input("Latitude (default 20.0 if unknown): ") or 20.0)
    longitude = float(input("Longitude (default 77.0 if unknown): ") or 77.0)

    # Create input DataFrame
    input_df = create_input_df(state, district, temp, precipitation, lai, month, year, latitude, longitude)

    # Make prediction
    result = predict_disease(input_df)

    # Display results
    print("\n=== Prediction Results ===")
    print(f"Predicted Disease: {result['predicted_disease']}")
    print(f"Confidence: {result['confidence']:.3f}")
    print("Risk Factors:")
    if result['risk_factors']:
        for rf in result['risk_factors']:
            print(f" - {rf}")
    else:
        print(" - None identified")

    print("\nAll Probabilities:")
    for disease, prob in result['all_probabilities']:
        print(f"  {disease}: {prob:.3f}")
