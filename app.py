import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import os

# --- INITIALIZE ---
nltk.download('stopwords')
nltk.download('wordnet')
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# --- LOAD NEW MODELS ---
# This loads the 'balanced' and 'bigram' models you just created
with open('sentiment_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('tfidf_vectorizer.pkl', 'rb') as f:
    tfidf = pickle.load(f)

def clean_input(text):
    # This must match your training cleaning function exactly!
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    return " ".join([lemmatizer.lemmatize(w) for w in words if w not in stop_words])

# --- UI ---
st.set_page_config(page_title="Flipkart Sentiment AI", page_icon="🛒")
st.title("🛒 Flipkart Sentiment Analyzer")
st.markdown("---")

user_input = st.text_area("Paste a review here to detect pain points:", 
                          placeholder="Example: The delivery was a waste of time...")

if st.button("🔍 Analyze Review"):
    if user_input.strip():
        # Process the input
        cleaned = clean_input(user_input)
        vec = tfidf.transform([cleaned])
        prediction = model.predict(vec)[0]
        prob = model.predict_proba(vec).max()

        # Display Result
        if prediction == 1:
            st.success(f"### 😊 Positive Sentiment ({prob:.1%})")
            st.write("Customer seems satisfied with the product.")
        else:
            st.error(f"### 😞 Negative Sentiment ({prob:.1%})")
            st.warning("**⚠️ Pain Point Detected:** This review suggests customer dissatisfaction. Consider investigating quality or logistics.")
    else:

        st.info("Please enter a review first.")

