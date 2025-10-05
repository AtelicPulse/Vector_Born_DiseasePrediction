import joblib
model_pkg = joblib.load('gradient_boosting_model_20251005_1645.pkl')
model = model_pkg['model']
label_encoder = model_pkg['label_encoder']