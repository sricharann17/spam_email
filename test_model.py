import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

# Load test data (you'll need to create/provide this)
def test_model():
    try:
        # Load model and vectorizer
        vectorizer = joblib.load('count_vectorizer.joblib')
        model = joblib.load('naive_bayes_model.joblib')
        
        # Test cases
        test_cases = [
            "URGENT: You have won a prize of $1000",  # Likely spam
            "Hi, when is our next meeting?",  # Likely ham
            "FREE VIAGRA NOW!!!",  # Likely spam
            "Please find attached the report for review"  # Likely ham
        ]
        
        # Process and predict
        vectors = vectorizer.transform(test_cases)
        predictions = model.predict(vectors)
        
        # Print results
        for text, pred in zip(test_cases, predictions):
            print(f"Text: {text}\nPrediction: {pred}\n")
            
    except FileNotFoundError:
        print("Error: Model files not found!")

if __name__ == "__main__":
    test_model()