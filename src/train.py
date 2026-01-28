# src/train.py

import pandas as pd
import numpy as np
from datetime import datetime, timezone
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import confusion_matrix, classification_report
from scipy.sparse import hstack
import joblib  # to save the trained model

# --------------------------
# 1. Load dataset
# --------------------------
df = pd.read_csv("data/fusers.csv")
print("Columns:", df.columns.tolist())

# --------------------------
# 2. Process datetime
# --------------------------
df['created_at'] = pd.to_datetime(df['created_at'], errors='coerce', utc=True)
df['account_age_days'] = (datetime.now(timezone.utc) - df['created_at']).dt.days
df['account_age_days'] = df['account_age_days'].fillna(0)

# Example rule for generating labels (replace with real labels if available)
df['is_fake'] = ((df['followers_count'] < 10) & (df['statuses_count'] < 5)).astype(int)

# --------------------------
# 3. Numeric features
# --------------------------
numeric_features = ['statuses_count', 'followers_count', 'friends_count', 
                    'favourites_count', 'listed_count', 'account_age_days']
df[numeric_features] = df[numeric_features].fillna(0)

# --------------------------
# 4. Boolean features
# --------------------------
bool_features = ['default_profile', 'default_profile_image', 'geo_enabled', 'profile_use_background_image']
for col in bool_features:
    if col in df.columns:
        df[col] = df[col].fillna(0).astype(int)
    else:
        df[col] = 0

# --------------------------
# 5. Text feature
# --------------------------
df['description'] = df['description'].fillna("")
tfidf = TfidfVectorizer(max_features=500)
X_text = tfidf.fit_transform(df['description'])

# --------------------------
# 6. Combine features
# --------------------------
X_num = df[numeric_features].values
X_bool = df[bool_features].values
X = hstack([X_num, X_bool, X_text])

# --------------------------
# 7. Labels
# --------------------------
y = df['is_fake'].values

# --------------------------
# 8. Train-test split
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --------------------------
# 9. Train LinearSVC with probabilities
# --------------------------
base_clf = LinearSVC()
clf = CalibratedClassifierCV(base_clf, cv=5)  # enables predict_proba
clf.fit(X_train, y_train)

# --------------------------
# 10. Evaluate
# --------------------------
y_pred = clf.predict(X_test)
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# --------------------------
# 11. Save model & vectorizer
# --------------------------
joblib.dump(clf, "models/fake_account_clf.pkl")
joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")
print("Model and vectorizer saved to 'models/'")
