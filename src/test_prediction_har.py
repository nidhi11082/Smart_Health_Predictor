import joblib
import pandas as pd

# Load model and test data
model = joblib.load('models/har_emergency_model.joblib')
df = pd.read_csv('data/test.csv')

X = df.drop(columns=['Activity'])
y = df['Activity']

sample = X.sample(1, random_state=42)
pred = model.predict(sample)

print("Actual Activity:", y.iloc[sample.index[0]])
print("Predicted Activity:", pred[0])
