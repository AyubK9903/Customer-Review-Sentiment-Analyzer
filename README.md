# Customer Review Sentiment Analyzer

An end-to-end Machine Learning project that classifies customer reviews into Positive, Negative, or Neutral sentiments. Built with Python, Scikit-Learn, and deployed via a simple web application.

## 🚀 Overview
Online platforms receive thousands of reviews daily. This project automates the process of understanding customer feedback using Natural Language Processing (NLP) and a Logistic Regression model trained on TF-IDF features. 

## 🛠️ Tech Stack
- **Language:** Python
- **Machine Learning:** Scikit-Learn, Pandas, NumPy
- **NLP:** NLTK, TF-IDF Vectorizer
- **Web Framework:** Flask
- **Environment:** Jupyter Notebook (for EDA and model training)

## 📁 Project Structure
```text
sentiment-analyzer/
├── app.py                   # Flask web application
├── requirements.txt         # All dependencies
├── README.md                # Project documentation
├── model/
│   ├── sentiment_model.pkl  # Saved trained model
│   └── tfidf_vectorizer.pkl # Saved TF-IDF vectorizer
├── notebooks/
│   └── sentiment_analysis.ipynb # Full ML pipeline notebook
├── data/
│   └── sample_reviews.csv   # Sample dataset
├── templates/
│   └── index.html           # Flask HTML template
└── static/
    └── style.css            # Stylesheet
```

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/sentiment-analyzer.git
   cd sentiment-analyzer
   ```

2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the web application:**
   ```bash
   python app.py
   ```

5. **Open your browser:**
   Navigate to `http://127.0.0.1:5000`

## 🧠 Model Training
If you want to retrain the model from scratch, navigate to the `notebooks/` folder and open `sentiment_analysis.ipynb` in Jupyter Notebook. Run all the cells, and the updated `.pkl` files will automatically be saved to the `model/` directory.

## 🔮 Future Scope
- Add support for multilingual sentiment analysis.
- Upgrade to transformer-based models (like BERT) for better handling of sarcasm and context.
- Create a dashboard for batch review upload and visual trend analysis.
