import streamlit as st
import re
import nltk
from nltk.corpus import stopwords
import pickle

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

# Load model and vectorizer
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

st.title("Spam SMS Detector")

user_input = st.text_area("Enter your SMS message:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a message to predict.")
    else:
        processed = preprocess_text(user_input)
        vect_input = vectorizer.transform([processed])
        prediction = model.predict(vect_input)[0]
        pred_prob = model.predict_proba(vect_input)[0][1] * 100  # Probability of spam

        if prediction == 1:
            st.error(f"This message is likely SPAM with confidence {pred_prob:.2f}%.")
        else:
            st.success(f"This message is NOT spam with confidence {(100 - pred_prob):.2f}%.")
