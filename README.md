# IMDB Sentiment Analyzer

A machine learning web app that classifies text as positive or negative sentiment, trained on 50,000 IMDB movie reviews.

**Accuracy: 88% on 25,000 held-out reviews**

## Tech stack

- Python, scikit-learn, Flask
- TF-IDF vectorization with bigrams
- Logistic regression classifier

## How it works

1. Raw text is vectorized using TF-IDF, which converts words into numerical features while downweighting common words
2. Bigrams (two-word phrases) capture context like "not good" vs "good"
3. Logistic regression predicts sentiment and returns a confidence score for each class

## Run locally

1. Clone the repo and navigate into it
2. Install dependencies: `pip install scikit-learn flask pandas numpy`
3. Download the IMDB dataset parquet files from HuggingFace into the project root:
   - [Train split](https://huggingface.co/datasets/stanfordnlp/imdb/resolve/main/plain_text/train-00000-of-00001.parquet)
   - [Test split](https://huggingface.co/datasets/stanfordnlp/imdb/resolve/main/plain_text/test-00000-of-00001.parquet)
4. Train the model: `python train.py`
5. Run the app: `python app.py`
6. Open `http://localhost:5000`

## Limitations

- Trained on movie reviews — may underperform on domain-specific text
- Does not handle sarcasm well
