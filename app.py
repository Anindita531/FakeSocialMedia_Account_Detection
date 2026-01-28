# app.py

from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
from scipy.sparse import hstack
import joblib

# --------------------------
# 1. Load trained model & vectorizer
# --------------------------
clf = joblib.load("models/fake_account_clf.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")

# --------------------------
# 2. Define request schema
# --------------------------
class AccountFeatures(BaseModel):
    statuses_count: int
    followers_count: int
    friends_count: int
    favourites_count: int
    listed_count: int
    account_age_days: int
    default_profile: int
    default_profile_image: int
    geo_enabled: int
    profile_use_background_image: int
    description: str

# --------------------------
# 3. Initialize FastAPI
# --------------------------
app = FastAPI(title="Fake Social Media Account Detection")

# --------------------------
# 4. Prediction endpoint
# --------------------------
@app.post("/predict")
def predict(account: AccountFeatures):
    # 4a. Numeric features
    numeric_features = [
        account.statuses_count,
        account.followers_count,
        account.friends_count,
        account.favourites_count,
        account.listed_count,
        account.account_age_days
    ]
    X_num = np.array(numeric_features).reshape(1, -1)

    # 4b. Boolean features
    bool_features = [
        account.default_profile,
        account.default_profile_image,
        account.geo_enabled,
        account.profile_use_background_image
    ]
    X_bool = np.array(bool_features).reshape(1, -1)

    # 4c. Text feature
    X_text = tfidf.transform([account.description])

    # 4d. Combine all features
    X = hstack([X_num, X_bool, X_text])

    # 4e. Make prediction
    pred = clf.predict(X)[0]
    return {"is_fake": int(pred)}

# --------------------------
# 5. Optional: Health check endpoint
# --------------------------
@app.get("/")
def read_root():
    return {"message": "Fake Social Media Account Detection API is running!"}
