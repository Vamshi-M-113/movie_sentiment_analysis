# 🎬 Movie Sentiment Analysis

A Machine Learning web application that analyzes the **sentiment of movie reviews** and predicts whether the review expresses a **positive or negative sentiment**.

## 🚀 Live Demo

👉 **Try the live application:**

[[Movie Sentiment Analyzer · Streamlit](https://moviesentimentanalysis-bppska8frgyyhbwb8acgnq.streamlit.app/)](https://moviesentimentanalysis-rhk68sfjcdu8dsbacid76i.streamlit.app/)

## 📌 Project Overview

This project uses **Natural Language Processing (NLP)** and Machine Learning to analyze movie reviews and classify them as **positive** or **negative**.

The project covers an end-to-end NLP workflow:

**Text Cleaning → Tokenization → Stopword Removal → Stemming → TF-IDF Vectorization → Logistic Regression → Sentiment Prediction → Streamlit Deployment**

## 🎯 Objective

The main objective is to build a Machine Learning model that can understand the sentiment expressed in movie reviews and classify each review as either:

- 😊 **Positive**
- 😞 **Negative**

The application provides a simple interface where users can enter a movie review and receive the predicted sentiment.

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- NLTK
- Joblib
- Streamlit
- Jupyter Notebook

## 🧠 Natural Language Processing

The movie reviews are preprocessed before being passed to the Machine Learning model.

### Text Preprocessing

The following preprocessing steps are performed:

- Convert text to lowercase
- Remove HTML tags
- Remove URLs
- Remove special characters and numbers
- Remove extra spaces
- Tokenize the text
- Remove stopwords
- Preserve important negative words such as `not`, `no`, `nor`, and `never`
- Apply stemming using **Porter Stemmer**

The cleaned text is then used for feature extraction.

## 🔤 TF-IDF Vectorization

**TF-IDF (Term Frequency-Inverse Document Frequency)** is used to convert the cleaned movie reviews into numerical features that can be understood by the Machine Learning model.

The trained TF-IDF vectorizer is saved and reused by the Streamlit application when processing new reviews.

## 🤖 Machine Learning Model

**Logistic Regression** was used as the classification model.

The model predicts the sentiment of a movie review based on the patterns learned from the training data.

### Prediction Classes

| Prediction  | Meaning                                   |
| ----------- | ----------------------------------------- |
| 😊 Positive | The review expresses a positive sentiment |
| 😞 Negative | The review expresses a negative sentiment |

## 💾 Model Deployment

The trained Machine Learning model and TF-IDF vectorizer are saved using **Joblib**:

```text
sentiment_model.pkl
tfidf_vectorizer.pkl
```

The Streamlit application loads these saved objects and applies the same preprocessing and feature transformation to new user reviews before generating a prediction.

## 🌐 Streamlit Application

The Streamlit application provides a simple interface for movie sentiment analysis.

Users can:

- Enter a movie review
- Analyze the review
- Receive a positive or negative sentiment prediction
- View a simple explanation of the prediction

### Application Workflow

```text
User enters movie review
          ↓
Text preprocessing
          ↓
Tokenization
          ↓
Stopword removal
          ↓
Stemming
          ↓
TF-IDF transformation
          ↓
Logistic Regression
          ↓
Sentiment Prediction
          ↓
Positive / Negative
```

## 📁 Project Structure

```text
movie_sentiment_analysis/
│
├── app.py
├── requirements.txt
├── movie_sentimental_analysis.ipynb
│
├── models/
│   ├── sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── README.md
└── .gitignore
```

## ⚙️ Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Move into the project directory:

```bash
cd movie_sentiment_analysis
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

Start the Streamlit application using:

```bash
streamlit run app.py
```

The application will open in your browser.

## 📊 Application Features

- 🎬 Movie review sentiment analysis
- 🧹 Automated text preprocessing
- 🔤 TF-IDF feature extraction
- 🤖 Logistic Regression prediction
- 🌐 Interactive Streamlit interface
- ⚡ Real-time sentiment prediction

## 🔮 Future Improvements

- Compare Logistic Regression with other classification models
- Improve model performance through hyperparameter tuning
- Add prediction confidence/probability
- Add sentiment visualization
- Improve the user interface
- Add support for multiple languages
- Deploy the application publicly

## 👨‍💻 Author

**Machapathri Vamshi**

B.Tech Information Technology Graduate | Data Science & Machine Learning

## 🔗 Links

**GitHub Repository:**
[Add your GitHub repository link here.](https://github.com/Vamshi-M-113/movie_sentiment_analysis)

**Live Application:**
[[Movie Sentiment Analyzer · Streamlit](https://moviesentimentanalysis-bppska8frgyyhbwb8acgnq.streamlit.app/)](https://moviesentimentanalysis-rhk68sfjcdu8dsbacid76i.streamlit.app/)

