Fake Review Detection System (Python + Streamlit)
================================================

Detect fake reviews using a TF-IDF + Logistic Regression model with an interactive Streamlit UI. Includes explanations via token contributions, sentiment, punctuation patterns, and repetition.

Features
--------
- Streamlit UI: input a review, get Prediction (Fake/Real), Confidence, and Explanations
- Explanations: sentiment, uppercase ratio, exclamation marks, repeated words, and top token contributions
- Model: TF-IDF features + Logistic Regression (optionally retrain with your CSV)
- Training: synthetic dataset by default; supports custom CSV `data/reviews.csv` (columns: `text,label`)
- Visuals: feature importance chart and highlighted suspicious tokens

Project Structure
-----------------
```
preprocess.py     # text cleaning + lemmatization + utilities
train_model.py    # trains model; saves vectorizer & classifier to models/
predict.py        # loads model and returns prediction + explanations
app.py            # Streamlit web app
requirements.txt  # dependencies
README.md         # this file
```

Local Setup
-----------
```
python -m venv .venv
. .venv/Scripts/activate  # on Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Train the Model
---------------
Option A – from Streamlit UI: open the app and click "Run Training".

Option B – from terminal:
```
python train_model.py
```
By default uses a synthetic dataset. If you provide a CSV at `data/reviews.csv` with columns `text,label` (0=real,1=fake), it will use that instead.

Run the App
-----------
```
streamlit run app.py
```
Then open the provided local URL in your browser.

Using Your Own Data
-------------------
Provide `data/reviews.csv` with columns:
- `text`: the review text
- `label`: 0 for real, 1 for fake

You can also upload this CSV directly in the app before training.

Deployment
----------
Streamlit Community Cloud
1. Push this repo to GitHub.
2. On Streamlit Community Cloud, create a new app pointing to `app.py`.
3. Ensure `requirements.txt` is present; the platform installs dependencies automatically.

Render (free web service)
1. Push to GitHub.
2. Create a new Web Service on Render.
3. Build command:
```
pip install -r requirements.txt
```
4. Start command:
```
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```
5. Add environment variable `PORT` (Render sets this automatically). Ensure persistent storage if you plan to train on the server:
   - Use a persistent disk for the `models/` directory if you want to retain trained models.

Notes
-----
- First run downloads NLTK data (VADER, stopwords, wordnet). Internet is required initially.
- To change model type or features, edit `train_model.py`.

License
-------
MIT


