import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle
from os import makedirs

df = pd.read_csv('data/Training.csv')
X = df.drop(columns=['prognosis'])
y = df['prognosis']

le = LabelEncoder()
y_encoded = le.fit_transform(y)

model = RandomForestClassifier()
model.fit(X, y_encoded)

makedirs("model", exist_ok=True)
with open("model/disease_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("model/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("Model and encoder saved.")
