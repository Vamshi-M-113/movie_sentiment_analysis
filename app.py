
import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer


# ============================================================
# NLTK SETUP
# ============================================================

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


# ============================================================
# LOAD MODEL AND TF-IDF VECTORIZER
# ============================================================

model = joblib.load("models/sentiment_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")


# ============================================================
# INITIALIZE PREPROCESSING TOOLS
# ============================================================

stop_words = set(stopwords.words("english"))

# Keep important negative words
stop_words.difference_update(
    {"not", "no", "nor", "never"}
)

stemmer = PorterStemmer()


# ============================================================
# TEXT PREPROCESSING
# ============================================================

def clean_review(text):

    # Convert text to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        "",
        text
    )

    # Keep only alphabets and spaces
    text = re.sub(
        r"[^a-zA-Z\s]",
        "",
        text
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    # Tokenization
    tokens = word_tokenize(text)

    # Remove stopwords
    tokens = [
        word
        for word in tokens
        if word not in stop_words
    ]

    # Apply stemming
    tokens = [
        stemmer.stem(word)
        for word in tokens
    ]

    # Convert tokens back to text
    return " ".join(tokens)


# ============================================================
# SENTIMENT WORD LISTS
# ============================================================

positive_words = {
    "amazing",
    "awesome",
    "excellent",
    "fantastic",
    "wonderful",
    "great",
    "good",
    "love",
    "loved",
    "enjoy",
    "enjoyed",
    "beautiful",
    "brilliant",
    "perfect",
    "best",
    "interesting",
    "impressive",
    "fun",
    "masterpiece",
    "recommend",
    "recommended"
}


negative_words = {
    "bad",
    "terrible",
    "awful",
    "horrible",
    "boring",
    "worst",
    "hate",
    "hated",
    "disappointing",
    "disappointed",
    "poor",
    "slow",
    "dull",
    "weak",
    "annoying",
    "waste",
    "confusing",
    "uninteresting",
    "dislike"
}


# ============================================================
# MIXED SENTIMENT DETECTION
# ============================================================

def detect_mixed_sentiment(text):

    # Convert review into lowercase words
    words = re.findall(
        r"\b[a-zA-Z]+\b",
        text.lower()
    )

    positive_count = 0
    negative_count = 0

    # Words that can reverse the meaning of the
    # following sentiment word
    negation_words = {
        "not",
        "never",
        "no",
        "neither",
        "hardly"
    }

    for i, word in enumerate(words):

        # Check whether the current word is
        # affected by a nearby negation
        previous_word = (
            words[i - 1]
            if i > 0
            else ""
        )

        is_negated = (
            previous_word in negation_words
        )

        if word in positive_words:

            if is_negated:
                negative_count += 1
            else:
                positive_count += 1

        elif word in negative_words:

            if is_negated:
                positive_count += 1
            else:
                negative_count += 1

    # Mixed sentiment when both positive and
    # negative sentiment signals are present
    if positive_count > 0 and negative_count > 0:
        return True

    return False


# ============================================================
# STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Movie Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)


# ============================================================
# CUSTOM CSS STYLING
# ============================================================

st.markdown(
    """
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
    """,
    unsafe_allow_html=True
)


# ============================================================
# APPLICATION INTERFACE
# ============================================================

st.markdown(
    '<div class="main-title">'
    '🎬 Movie Sentiment Analyzer'
    '</div>',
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


# ============================================================
# PREDICTION
# ============================================================

if st.button("✨ Analyze Sentiment"):

    # --------------------------------------------------------
    # CHECK EMPTY INPUT
    # --------------------------------------------------------

    if review.strip() == "":
        st.warning(
            "Please enter a movie review first."
        )

    else:

        st.markdown("---")

        st.markdown(
            "### 📊 Sentiment Analysis Result"
        )

        # ----------------------------------------------------
        # CHECK FOR MIXED SENTIMENT
        # ----------------------------------------------------

        is_mixed = detect_mixed_sentiment(review)

        if is_mixed:

            # -----------------------------------------------
            # MIXED SENTIMENT
            # -----------------------------------------------

            st.warning("🔄 Mixed Sentiment")

            st.markdown(
                "### 🎭 This review contains both positive and negative opinions!"
            )

            st.markdown(
                "The review contains expressions associated "
                "with both positive and negative sentiment."
            )

        else:

            # -----------------------------------------------
            # CLEAN REVIEW
            # -----------------------------------------------

            cleaned_review = clean_review(review)

            # -----------------------------------------------
            # TF-IDF TRANSFORMATION
            # -----------------------------------------------

            transformed_review = tfidf.transform(
                [cleaned_review]
            )

            # -----------------------------------------------
            # MODEL PREDICTION
            # -----------------------------------------------

            prediction = model.predict(
                transformed_review
            )[0]

            prediction = str(
                prediction
            ).lower()

            # -----------------------------------------------
            # MODEL CONFIDENCE
            # -----------------------------------------------

            confidence = None

            if hasattr(
                model,
                "predict_proba"
            ):

                probabilities = model.predict_proba(
                    transformed_review
                )[0]

                confidence = max(
                    probabilities
                ) * 100

            # -----------------------------------------------
            # POSITIVE RESULT
            # -----------------------------------------------

            if prediction == "positive":

                st.success(
                    "😊 Positive Review"
                )

                st.markdown(
                    "### 🌟 This review expresses a positive sentiment!"
                )

                st.markdown(
                    "The model identified the review as positive "
                    "based on the words and patterns in the text."
                )

            # -----------------------------------------------
            # NEGATIVE RESULT
            # -----------------------------------------------

            elif prediction == "negative":

                st.error(
                    "😞 Negative Review"
                )

                st.markdown(
                    "### 💔 This review expresses a negative sentiment!"
                )

                st.markdown(
                    "The model identified the review as negative "
                    "based on the words and patterns in the text."
                )

            # -----------------------------------------------
            # UNEXPECTED MODEL OUTPUT
            # -----------------------------------------------

            else:

                st.info(
                    f"Prediction: {prediction.title()}"
                )

            # -----------------------------------------------
            # DISPLAY CONFIDENCE
            # -----------------------------------------------

            if confidence is not None:

                st.markdown(
                    f"**Prediction Confidence: {confidence:.2f}%**"
                )

        st.markdown("---")

        st.caption(
            "Prediction generated using the trained "
            "Logistic Regression model and TF-IDF."
        )
