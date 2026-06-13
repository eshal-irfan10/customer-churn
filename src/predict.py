import joblib
import numpy as np

model = joblib.load("models/model.pkl")

def predict(input_data):
    prediction = model.predict(np.array(input_data).reshape(1, -1))
    return prediction[0]