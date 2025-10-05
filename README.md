# Disease Prediction System

This project provides a machine learning pipeline to predict likely disease outbreaks based on environmental and epidemiological inputs. It uses a pre-trained model (`.pkl` file) and a simple Python script for interactive predictions.

---

Project Structure

```git push -u origin main
TY_Model_Project/
│
├── gradient_boosting_model_20251005_1645.pkl   # Pre-trained model file
├── test.py                                     # Example prediction script
├── user_inputs.py                              # Interactive prediction script
└── README.md                                  
```

---

## Setup Instructions

### 1. **Python Environment**

- **Recommended:** Python 3.10 or 3.11
- **Required Packages:**  
  - `pandas`
  - `numpy`
  - `scikit-learn==1.5.2` *(must match the version used for model training)*
  - `joblib`

#### Install dependencies:

```sh
pip install pandas numpy scikit-learn==1.5.2 joblib
```

> **Note:**  
> If you get errors about scikit-learn version mismatch, ensure you install the version used to train the model (`1.5.2`).

---

### 2. **Model File**

Ensure `gradient_boosting_model_20251005_1645.pkl` is present in your project directory.  
This file contains the trained model and encoders.

---

## Running Predictions

A. Interactive Prediction (Recommended)

Run the following command in your terminal:

```sh
python user_inputs.py
```

You will be prompted to enter:
- State
- District
- Temperature (in Kelvin)
- Precipitation
- Leaf Area Index (LAI)
- Month (1-12)
- Year
- Latitude (default 20.0 if unknown)
- Longitude (default 77.0 if unknown)

After entering the details, the script will display:
- Predicted Disease
- Confidence score
- Risk factors
- Probabilities for all diseases

---

B. Example Prediction (Scripted)**

You can also run:

```sh
python test.py
```

This script uses hardcoded example values and prints the prediction results.

Troubleshooting: 

- Model loading errors:  
  - Make sure the `.pkl` file exists and is in the correct directory.
  - Ensure your `scikit-learn` version matches the one used during model training (`1.5.2`).

- Missing packages:
  - Install any missing packages using `pip install <package-name>`.

- Input errors:  
  - Ensure you enter valid numbers for temperature, precipitation, LAI, month, year, latitude, and longitude.

