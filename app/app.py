import streamlit as st
import joblib 
import re
st.set_page_config(
    page_title="Movie Review Sentiment",
    page_icon="🎬"
)

st.title("Movie Review Sentiment Analysis 🎬")
st.write("Enter a movie review and I will predict whether it is Positive or Negative.")

@st.cache_resource
def load_files():
    model = joblib.load("movie_review_model.pkl")
    tfidf = joblib.load("tfidf.pkl")
    return model, tfidf

model, tfidf = load_files()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

EMOJI = {
    "positive": "😊",
    "negative": "😞"
}

review = st.text_area(
    "Your Movie Review",
    placeholder="Example: This movie was amazing. The acting and story were excellent!"
)

if st.button("Detect Sentiment"):
    if review.strip() == "":
        st.warning("Please enter a movie review first.")
    else:
        vec = tfidf.transform([clean_text(review)])
        sentiment = str(model.predict(vec)[0]).lower()

        st.success(
            f"Sentiment: {EMOJI.get(sentiment, '')} {sentiment.upper()}"
        )
