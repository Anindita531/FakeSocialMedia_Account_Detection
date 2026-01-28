import joblib
from preprocess import clean_text

model = joblib.load("models/naive_bayes.pkl")
tfidf = joblib.load("models/tfidf.pkl")

def predict_account(text):
    text = clean_text(text)
    vec = tfidf.transform([text])
    return model.predict(vec)[0]
