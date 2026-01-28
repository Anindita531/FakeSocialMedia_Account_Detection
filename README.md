# Fake Social Media Account Detection API

This project is a **FastAPI-based machine learning API** that predicts whether a social media account is **fake or genuine** using a trained ML model.

The model uses a combination of:
- **Numeric features** (followers, friends, statuses, etc.)
- **Boolean profile features**
- **Text features** from the account description (TF-IDF)

---

## 📁 Project Structure

```
FakeSocialMedia_Account_Detection/
│
├── data/                     # Dataset files (if any)
├── models/                   # Saved ML models
│   ├── fake_account_clf.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── svm.pkl
│   └── naive_bayes.pkl
│
├── notebooks/                # Jupyter notebooks (training, experiments)
├── src/                      # Source utilities (optional)
├── app.py                    # FastAPI application
└── README.md                 # Project documentation
```

---

## ⚙️ Tech Stack

- **Python 3.10+**
- **FastAPI** – REST API framework
- **scikit-learn** – Machine Learning models
- **TF-IDF Vectorizer** – Text feature extraction
- **Joblib** – Model serialization
- **Uvicorn** – ASGI server

---

## 🚀 How to Run the Project

### 1️⃣ Install Dependencies

```bash
pip install fastapi uvicorn scikit-learn numpy scipy joblib
```

---

### 2️⃣ Start the FastAPI Server

Run this command from the project root directory:

```bash
uvicorn app:app --reload
```

Server will start at:

```
http://127.0.0.1:8000
```

---

## 🔍 API Endpoints

### ✅ Health Check

**GET /**

```json
{
  "message": "Fake Social Media Account Detection API is running!"
}
```

---

### 🔮 Predict Fake Account

**POST /predict**

#### Request Body (JSON)

```json
{
  "statuses_count": 29,
  "followers_count": 19,
  "friends_count": 255,
  "favourites_count": 1,
  "listed_count": 0,
  "account_age_days": 6000,
  "default_profile": 1,
  "default_profile_image": 1,
  "geo_enabled": 1,
  "profile_use_background_image": 1,
  "description": "Real estate sales"
}
```

#### Response

```json
{
  "is_fake": 0
}
```

> **0 → Genuine Account**  
> **1 → Fake Account**

---

## 🧪 Testing via Swagger UI

FastAPI provides an interactive UI:

👉 Open in browser:
```
http://127.0.0.1:8000/docs
```

You can test the `/predict` endpoint directly from there.

---

## 📊 Model Performance

```
Accuracy: 99%
Precision (Fake): 0.96
Recall (Fake): 0.97
F1-score: 0.97
```

The model was trained using TF-IDF + numerical profile features.

---

## ❗ Common Errors & Fixes

### 🔴 UnpicklingError

**Cause:** Model saved with `joblib` but loaded using `pickle`

✅ **Fix:** Always load using `joblib.load()`

---

### 🔴 FileNotFoundError

**Cause:** Incorrect model path

✅ **Fix:** Ensure files exist in the `models/` folder and paths are correct

---

## 📌 Future Improvements

- Add probability score (`predict_proba`)
- Dockerize the application
- Add frontend (React / Streamlit)
- Add batch prediction support

---

## 👩‍💻 Author

**Anindita Ghosh**  
B.Tech IT | Aspiring Software Engineer  

---

⭐ If you like this project, feel free to star it and build on top of it!

