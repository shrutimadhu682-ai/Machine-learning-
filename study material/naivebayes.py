
import pandas as pd
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder

# Dataset
data = {
    "Outlook": [
        "Sunny", "Sunny", "Overcast", "Rain",
        "Rain", "Rain", "Overcast", "Sunny",
        "Sunny", "Rain", "Sunny", "Overcast",
        "Overcast", "Rain"
    ],
    "Temperature": [
        "Hot", "Hot", "Hot", "Mild",
        "Cool", "Cool", "Cool", "Mild",
        "Cool", "Mild", "Mild", "Mild",
        "Hot", "Mild"
    ],
    "Humidity": [
        "High", "High", "High", "High",
        "Normal", "Normal", "Normal", "High",
        "Normal", "Normal", "Normal", "High",
        "Normal", "High"
    ],
    "Wind": [
        "Weak", "Strong", "Weak", "Weak",
        "Weak", "Strong", "Strong", "Weak",
        "Weak", "Weak", "Strong", "Strong",
        "Weak", "Strong"
    ],
    "PlayTennis": [
        "No", "No", "Yes", "Yes",
        "Yes", "No", "Yes", "No",
        "Yes", "Yes", "Yes", "Yes",
        "Yes", "No"
    ]
}

df = pd.DataFrame(data)

print("Original Dataset")
print(df)

# Separate features from output
X = df.drop("PlayTennis", axis=1)
y = df["PlayTennis"]

# Encode categorical features
encoder = OrdinalEncoder()
X_encoded = encoder.fit_transform(X)

# Calculate prior probabilities
print("\nClass Probabilities")
print(y.value_counts(normalize=True))

# Training Naive Bayes model
model = CategoricalNB(alpha=0)
model.fit(X_encoded, y)

# Conditional probabilities
print("\nConditional Probabilities")

for i, feature in enumerate(X.columns):
    print(f"\n{feature}:")
    print(model.feature_log_prob_[i])

# Predict new weather
new_weather = pd.DataFrame({
    "Outlook": ["Sunny"],
    "Temperature": ["Hot"],
    "Humidity": ["Normal"],
    "Wind": ["Weak"]
})

new_encoded = encoder.transform(new_weather)

prediction = model.predict(new_encoded)
probability = model.predict_proba(new_encoded)

print("\nNew Weather:", new_weather.to_dict(orient="records"))
print("Prediction:", prediction[0])

for cls, prob in zip(model.classes_, probability[0]):
    print(f"P({cls} | Weather) = {prob:.4f}")
