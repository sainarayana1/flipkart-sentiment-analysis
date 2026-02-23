import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import os

# --- 1. CLOUD INITIALIZATION ---
# These must be at the top so the server downloads them on startup
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# --- 2. LOAD ASSETS ---
# Using absolute path logic to prevent "File Not Found" on the server
curr_path = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(curr_path, 'sentiment_model.pkl')
tfidf_path = os.path.join(curr_path, 'tfidf_vectorizer.pkl')

with open(model_path, 'rb') as f:
    model = pickle.load(f)
with open(tfidf_path, 'rb') as f:
    tfidf = pickle.load(f)

# --- 3. HELPER FUNCTION ---
def clean_input(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    return " ".join([lemmatizer.lemmatize(w) for w in words if w not in stop_words])

# --- 4. STREAMLIT UI ---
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
