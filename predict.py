import argparse
from typing import Optional

import joblib
import pandas as pd
import numpy as np


MODEL_PATH = 'gradient_boosting_model_20251005_1645.pkl'


def _load_model(package_path: str):
    model_package = joblib.load(package_path)
    model = model_package['model']
    label_encoder = model_package['label_encoder']
    return model, label_encoder


def _build_input_row(
    state: str,
    district: str,
    temp_celsius: float,
    precipitation: float,
    lai: float,
    month: int,
    year: int,
    cases: int,
    deaths: int = 0,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
):
    if latitude is None:
        latitude = 20.0
    if longitude is None:
        longitude = 77.0

    # Model was trained with 'Temp' in Kelvin; convert here for consistency
    temp_kelvin = temp_celsius + 273.15

    season_map = {
        12: 1,
        1: 1,
        2: 1,
        3: 2,
        4: 2,
        5: 2,
        6: 3,
        7: 3,
        8: 3,
        9: 4,
        10: 4,
        11: 4,
    }
    major_cities = [
        (28.6139, 77.2090),  # Delhi
        (19.0760, 72.8777),  # Mumbai
        (13.0827, 80.2707),  # Chennai
    ]

    input_df = pd.DataFrame({
        'mon': [month],
        'year': [year],
        'Temp': [temp_kelvin],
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
        'dengue_risk_env': [
            ((temp_kelvin - 273.15) > 25)
            and (precipitation > 0.1)
            and (month in [6, 7, 8, 9])
        ],
        'malaria_risk_env': [
            (precipitation > 0.05)
            and (lai > 10)
            and (month in [6, 7, 8, 9])
        ],
        'cholera_risk_env': [
            ((temp_kelvin - 273.15) > 30) and (month in [3, 4, 5])
        ],
        'min_dist_major_city': [
            min([
                np.sqrt(
                    (latitude - lat) ** 2 + (longitude - lon) ** 2
                )
                for lat, lon in major_cities
            ])
        ],
        'is_near_major_city': [0],
        'mortality_rate': [deaths / cases if cases > 0 else 0],
        'high_mortality': [
            1 if (deaths / cases if cases > 0 else 0) > 0.05 else 0
        ],
    })

    input_df['is_near_major_city'] = (
        input_df['min_dist_major_city'] < 2.0
    ).astype(int)
    return input_df


def predict_once(
    state: str,
    district: str,
    temp_celsius: float,
    precipitation: float,
    lai: float,
    month: int,
    year: int,
    cases: int,
    deaths: int = 0,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    model_path: str = MODEL_PATH,
):
    model, label_encoder = _load_model(model_path)
    input_df = _build_input_row(
        state,
        district,
        temp_celsius,
        precipitation,
        lai,
        month,
        year,
        cases,
        deaths,
        latitude,
        longitude,
    )

    pred_class = model.predict(input_df)[0]
    pred_proba = model.predict_proba(input_df)[0]
    predicted_disease = label_encoder.inverse_transform([pred_class])[0]

    disease_probabilities = {
        disease: float(prob)
        for disease, prob in zip(label_encoder.classes_, pred_proba)
    }
    sorted_probs = sorted(
        disease_probabilities.items(), key=lambda x: x[1], reverse=True
    )

    risk_factors = []
    if input_df['dengue_risk_env'].iloc[0]:
        risk_factors.append('High Dengue risk conditions')
    if input_df['malaria_risk_env'].iloc[0]:
        risk_factors.append('High Malaria risk conditions')
    if input_df['cholera_risk_env'].iloc[0]:
        risk_factors.append('High Cholera risk conditions')
    if input_df['high_mortality'].iloc[0]:
        risk_factors.append('High mortality rate')
    if input_df['is_near_major_city'].iloc[0]:
        risk_factors.append('Near major urban center')

    return {
        'predicted_disease': predicted_disease,
        'confidence': float(np.max(pred_proba)),
        'all_probabilities': sorted_probs,
        'risk_factors': risk_factors,
    }


def _build_cli():
    parser = argparse.ArgumentParser(
        description=(
            'Disease prediction (single inference). Temperatures in Celsius.'
        )
    )
    parser.add_argument('--state', required=True)
    parser.add_argument('--district', required=True)
    parser.add_argument(
        '--temp_c', type=float, required=True, help='Temperature in Celsius'
    )
    parser.add_argument(
        '--precip', type=float, required=True, help='Precipitation'
    )
    parser.add_argument('--lai', type=float, required=True)
    parser.add_argument('--month', type=int, required=True)
    parser.add_argument('--year', type=int, required=True)
    parser.add_argument('--cases', type=int, required=True)
    parser.add_argument('--deaths', type=int, default=0)
    parser.add_argument('--lat', type=float)
    parser.add_argument('--lon', type=float)
    parser.add_argument('--model', default=MODEL_PATH)
    return parser


if __name__ == '__main__':
    args = _build_cli().parse_args()
    res = predict_once(
        state=args.state,
        district=args.district,
        temp_celsius=args.temp_c,
        precipitation=args.precip,
        lai=args.lai,
        month=args.month,
        year=args.year,
        cases=args.cases,
        deaths=args.deaths,
        latitude=args.lat,
        longitude=args.lon,
        model_path=args.model,
    )

    print('Predicted Disease:', res['predicted_disease'])
    print('Confidence:', f"{res['confidence']:.3f}")
    print('Risk Factors:', res['risk_factors'])
    print('All Probabilities:')
    for disease, prob in res['all_probabilities']:
        print('  ', disease, f"{prob:.3f}")


