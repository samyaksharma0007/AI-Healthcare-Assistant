import joblib

# Load model + vectorizer
model = joblib.load("src/disease_model.pkl")
vectorizer = joblib.load("src/text_vectorizer.pkl")

def predict_disease(symptom_text):
    X = vectorizer.transform([symptom_text])
    prediction = model.predict(X)
    return prediction[0]

# Test
if __name__ == "__main__":
    test_input = "I have a rash on my skin and peeling"
    print("Predicted disease:", predict_disease(test_input))
