import joblib
from sklearn.ensemble import RandomForestClassifier
from data_preprocessing import load_data, preprocess_data

df = load_data()
X_train, X_test, y_train, y_test = preprocess_data(df)

model = RandomForestClassifier()
model.fit(X_train, y_train)

joblib.dump(model, "models/model.pkl")

print("Model trained and saved!")
