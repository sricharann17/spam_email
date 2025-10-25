import streamlit as st
import joblib
import re
import numpy as np
import PyPDF2
import io

# Enhanced preprocessing function
def preprocess_text(text):
    """Enhanced text preprocessing"""
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove numbers and special characters but keep important spam indicators
    text = re.sub(r'[^a-zA-Z\s!$%]', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text

def extract_text_from_pdf(pdf_file):
    """Extract text from uploaded PDF file"""
    try:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {str(e)}")
        return None

# Load vectorizer and model
@st.cache_resource
def load_model():
    try:
        vectorizer = joblib.load('count_vectorizer.joblib')
        model = joblib.load('naive_bayes_model.joblib')
        return vectorizer, model
    except FileNotFoundError:
        st.error("Model files not found. Please ensure model files are in the correct directory.")
        return None, None

def predict_spam(text, vectorizer, model):
    """Predict if text is spam or ham"""
    processed_text = preprocess_text(text)
    text_vector = vectorizer.transform([processed_text])
    prediction = model.predict(text_vector)[0]
    probabilities = model.predict_proba(text_vector)[0]
    confidence = np.max(probabilities)
    return prediction, confidence, probabilities

def main():
    st.title("📩 Enhanced Email Spam Detector")
    st.write("Upload PDF emails or enter text to classify as Spam or Ham!")

    vectorizer, model = load_model()
    if not vectorizer or not model:
        st.stop()

    # Input method selection
    input_method = st.radio("Choose input method:", ["Text Input", "PDF Upload"])

    if input_method == "Text Input":
        email_input = st.text_area("Enter email content here:")
        if st.button("Predict Text"):
            if not email_input.strip():
                st.warning("Please enter some text to analyze")
                st.stop()
            text_to_analyze = email_input
            
            prediction, confidence, probabilities = predict_spam(text_to_analyze, vectorizer, model)
            display_results(prediction, confidence, probabilities)

    else:
        uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
        if uploaded_file is not None:
            if st.button("Analyze PDF"):
                text_content = extract_text_from_pdf(uploaded_file)
                if text_content:
                    st.write("📄 Extracted Text Preview:")
                    st.write(text_content[:500] + "..." if len(text_content) > 500 else text_content)
                    
                    prediction, confidence, probabilities = predict_spam(text_content, vectorizer, model)
                    display_results(prediction, confidence, probabilities)

def display_results(prediction, confidence, probabilities):
    """Display prediction results with styling"""
    CONFIDENCE_THRESHOLD = 0.75
    
    st.write("---")
    st.write("### Prediction Results")
    
    if confidence < CONFIDENCE_THRESHOLD:
        st.warning(f"⚠️ Uncertain Prediction | Confidence: {confidence:.2f}")
    elif prediction == "spam":
        st.error(f"🚫 SPAM Detected | Confidence: {confidence:.2f}")
    else:
        st.success(f"✅ HAM (Safe) | Confidence: {confidence:.2f}")
    
    # Show detailed probabilities
    col1, col2 = st.columns(2)
    with col1:
        st.write("Spam Probability:", f"{probabilities[1]:.2%}")
    with col2:
        st.write("Ham Probability:", f"{probabilities[0]:.2%}")

if __name__ == "__main__":
    main()
