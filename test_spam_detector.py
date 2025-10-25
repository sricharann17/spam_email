import unittest
from app import preprocess_text
import joblib
import numpy as np

class TestSpamDetector(unittest.TestCase):
    def setUp(self):
        self.vectorizer = joblib.load('count_vectorizer.joblib')
        self.model = joblib.load('naive_bayes_model.joblib')

    def test_preprocess_text(self):
        test_text = "CHECK THIS LINK! http://test.com FREE $$$"
        processed = preprocess_text(test_text)
        self.assertEqual(processed, "check this link free")

    def test_spam_prediction(self):
        spam_texts = [
            "FREE VIAGRA NOW!!! CLICK HERE",
            "WIN $1000000 INSTANTLY",
            "URGENT: Your account needs verification"
        ]
        
        for text in spam_texts:
            processed = preprocess_text(text)
            vector = self.vectorizer.transform([processed])
            prediction = self.model.predict(vector)[0]
            confidence = np.max(self.model.predict_proba(vector)[0])
            print(f"Text: {text}\nPrediction: {prediction}\nConfidence: {confidence:.2f}\n")

    def test_ham_prediction(self):
        ham_texts = [
            "Hi, when is our next meeting?",
            "Please review the attached document",
            "The project deadline is next week"
        ]
        
        for text in ham_texts:
            processed = preprocess_text(text)
            vector = self.vectorizer.transform([processed])
            prediction = self.model.predict(vector)[0]
            confidence = np.max(self.model.predict_proba(vector)[0])
            print(f"Text: {text}\nPrediction: {prediction}\nConfidence: {confidence:.2f}\n")

if __name__ == '__main__':
    unittest.main(verbosity=2)