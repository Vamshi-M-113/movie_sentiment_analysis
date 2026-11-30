import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# --------------------------------
# NLTK Setup
# --------------------------------

nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# --------------------------------
# Load Model and TF-IDF Vectorizer
# --------------------------------

model = joblib.load('models/sentiment_model.pkl')
tfidf = joblib.load('models/tfidf_vectorizer.pkl')

# --------------------------------
# Initialize Preprocessing Tools
# --------------------------------

stop_words = set(stopwords.words('english'))
stop_words.difference_update({'not', 'no', 'nor', 'never'})

stemmer = PorterStemmer()

# --------------------------------
# Text Preprocessing Function
# --------------------------------

def clean_review(text):

    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    tokens = word_tokenize(text)

    tokens = [word for word in tokens if word not in stop_words]

    tokens = [stemmer.stem(word) for word in tokens]

    cleaned_text = ' '.join(tokens)

    return cleaned_text

# --------------------------------
# Streamlit Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Movie Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)

# --------------------------------
# Custom CSS Styling
# --------------------------------

st.markdown("""
<style>

.stApp {
    background-image: linear-gradient(
        rgba(0, 0, 0, 0.55),
        rgba(0, 0, 0, 0.65)
    ),
    url("https://images.unsplash.com/photo-1489599849927-2ee91cede3ba");

    background-size: cover;
    background-position: center 75%;
    background-repeat: no-repeat;
    background-attachment: fixed;
    color: white;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stMain"] {
    background: transparent;
}

[data-testid="stAppViewContainer"] {
    background: transparent;
}



.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #F5C518;
    margin-bottom: 10px;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #C9D1D9;
    margin-bottom: 30px;
}

.review-box {
    background-color: #1E293B;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #334155;
}

.stButton > button {
    width: 100%;
    background-color: #F5C518;
    color: #111827;
    font-weight: bold;
    border-radius: 10px;
    height: 50px;
    border: none;
}

.stButton > button:hover {
    background-color: #FFD84D;
    color: #111827;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------
# Application Interface
# --------------------------------

st.markdown(
    '<div class="main-title">🎬 Movie Sentiment Analyzer</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Discover the sentiment behind your movie reviews'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")

st.markdown("### ✍️ Enter your movie review")

review = st.text_area(
    "Write your review below:",
    placeholder="Type your movie review here...",
    height=200
)

st.markdown("---")

# --------------------------------
# Prediction
# --------------------------------

if st.button("✨ Analyze Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a movie review first.")

    else:

        cleaned_review = clean_review(review)

        transformed_review = tfidf.transform([cleaned_review])

        prediction = model.predict(transformed_review)[0]

        st.markdown("---")

        st.markdown("### 📊 Sentiment Analysis Result")

        if prediction.lower() == "positive":

            st.success("😊 Positive Review")

            st.markdown(
                "### 🌟 This review expresses a positive sentiment!"
            )

            st.markdown(
                "The model identified the review as positive "
                "based on the words and patterns in the text."
            )

        else:

            st.error("😞 Negative Review")

            st.markdown(
                "### 💔 This review expresses a negative sentiment!"
            )

            st.markdown(
                "The model identified the review as negative "
                "based on the words and patterns in the text."
            )

        st.markdown("---")

        st.caption(
            "Prediction generated using the trained "
            "Logistic Regression model and TF-IDF."
        )