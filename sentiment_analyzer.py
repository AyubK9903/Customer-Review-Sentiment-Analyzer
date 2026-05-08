# ─────────────────────────────────────────────────────────────────
#  Customer Review Sentiment Analyzer
#  A simple ML-powered tool to classify customer reviews as
#  Positive, Negative, or Neutral using TF-IDF + Logistic Regression
# ─────────────────────────────────────────────────────────────────

import re
import pickle
import os
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download required NLTK assets quietly — only happens the very first time
nltk.download('punkt',     quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

stop_words = set(stopwords.words('english'))
stemmer    = PorterStemmer()


# ── Text Preprocessing ────────────────────────────────────────────

def preprocess(text):
    text   = str(text).lower()
    text   = re.sub(r'http\S+|www\S+', '', text)   # remove URLs
    text   = re.sub(r'[^a-z\s]', '', text)          # letters and spaces only
    tokens = word_tokenize(text)
    tokens = [stemmer.stem(w) for w in tokens
              if w not in stop_words and len(w) > 1]
    return ' '.join(tokens)


# ── Dataset Loading ───────────────────────────────────────────────

class DataLoader:

    def __init__(self, filepath):
        self.filepath = filepath
        self.df       = None

    def load(self):
        if not os.path.exists(self.filepath):
            print(f"File not found: {self.filepath}")
            return False

        self.df = pd.read_csv(self.filepath)
        self.df.dropna(subset=['review_text', 'sentiment'], inplace=True)
        self.df['clean_text'] = self.df['review_text'].apply(preprocess)

        print(f"\nLoaded {len(self.df)} reviews from '{self.filepath}'")
        print("\nClass Distribution:")
        print(self.df['sentiment'].value_counts().to_string())
        return True

    def get_splits(self, test_size=0.2):
        return train_test_split(
            self.df['clean_text'],
            self.df['sentiment'],
            test_size=test_size,
            random_state=42,
            stratify=self.df['sentiment']
        )


# ── Sentiment Model ───────────────────────────────────────────────

class SentimentClassifier:

    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
        self.model      = LogisticRegression(C=1.0, max_iter=1000,
                                             solver='lbfgs',
                                             multi_class='multinomial')
        self.trained    = False

    def train(self, X_train, y_train):
        X_vec = self.vectorizer.fit_transform(X_train)
        self.model.fit(X_vec, y_train)
        self.trained = True
        print("\nModel trained successfully.")

    def evaluate(self, X_test, y_test):
        if not self.trained:
            print("Please train the model before evaluating.")
            return

        X_vec  = self.vectorizer.transform(X_test)
        y_pred = self.model.predict(X_vec)
        acc    = accuracy_score(y_test, y_pred)

        print("\n---------- MODEL EVALUATION ----------")
        print(f"Overall Accuracy : {acc * 100:.2f}%")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        print("--------------------------------------")

    def predict(self, raw_text):
        if not self.trained:
            print("Model is not ready. Train or load a saved model first.")
            return None, None

        cleaned    = preprocess(raw_text)
        features   = self.vectorizer.transform([cleaned])
        label      = self.model.predict(features)[0]
        confidence = self.model.predict_proba(features).max() * 100
        return label, confidence

    def save(self, directory='model'):
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, 'sentiment_model.pkl'), 'wb') as f:
            pickle.dump(self.model, f)
        with open(os.path.join(directory, 'tfidf_vectorizer.pkl'), 'wb') as f:
            pickle.dump(self.vectorizer, f)
        print(f"\nModel saved to '{directory}/' folder.")

    def load(self, directory='model'):
        model_path = os.path.join(directory, 'sentiment_model.pkl')
        vec_path   = os.path.join(directory, 'tfidf_vectorizer.pkl')

        if not os.path.exists(model_path) or not os.path.exists(vec_path):
            return False   # nothing saved yet — silent fail on startup

        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        with open(vec_path, 'rb') as f:
            self.vectorizer = pickle.load(f)

        self.trained = True
        print("Saved model loaded successfully.")
        return True


# ── Report Generator ──────────────────────────────────────────────

class ReportGenerator:

    def __init__(self, classifier: SentimentClassifier):
        self.classifier = classifier

    def generate(self, reviews: list):
        if not reviews:
            print("No reviews to analyse.")
            return

        counts = {'Positive': 0, 'Negative': 0, 'Neutral': 0}
        icons  = {'Positive': '[+]', 'Negative': '[-]', 'Neutral': '[~]'}

        print("\n---------- BATCH SENTIMENT REPORT ----------")
        for i, review in enumerate(reviews, start=1):
            label, conf = self.classifier.predict(review)
            if label:
                counts[label] += 1
                preview = review[:65] + ('...' if len(review) > 65 else '')
                print(f"  {icons[label]} Review {i:02d} | {label} ({conf:.1f}%) | {preview}")

        print("--------------------------------------------")
        print(f"  Positive : {counts['Positive']} reviews")
        print(f"  Negative : {counts['Negative']} reviews")
        print(f"  Neutral  : {counts['Neutral']} reviews")
        print(f"  Total    : {sum(counts.values())} reviews")
        print("--------------------------------------------\n")


# ── Main Application ──────────────────────────────────────────────

def main():
    classifier = SentimentClassifier()
    report_gen = ReportGenerator(classifier)

    # Try to load a previously saved model on startup
    classifier.load()

    while True:
        print("\n─── CUSTOMER REVIEW SENTIMENT ANALYZER ───")
        print("  1. Load Dataset and Train Model")
        print("  2. Analyse a Single Review")
        print("  3. Batch Analyse Multiple Reviews")
        print("  4. View Evaluation Metrics")
        print("  5. Save Trained Model")
        print("  6. Exit")
        choice = input("\nEnter choice: ").strip()

        if choice == '6':
            break

        elif choice == '1':
            path = input("Enter CSV file path (e.g. data/reviews.csv): ").strip()
            loader = DataLoader(path)
            if loader.load():
                X_train, X_test, y_train, y_test = loader.get_splits()
                classifier.train(X_train, y_train)
                classifier.evaluate(X_test, y_test)

        elif choice == '2':
            review = input("\nPaste your customer review below:\n> ").strip()
            if not review:
                print("No input detected. Please enter some review text.")
                continue
            label, conf = classifier.predict(review)
            if label:
                badge = {'Positive': '(+)', 'Negative': '(-)', 'Neutral': '(~)'}
                print(f"\n  Sentiment  : {badge[label]} {label}")
                print(f"  Confidence : {conf:.1f}%")

        elif choice == '3':
            print("Enter one review per line. Type DONE when finished:\n")
            reviews = []
            while True:
                line = input("  > ").strip()
                if line.upper() == 'DONE':
                    break
                if line:
                    reviews.append(line)
            report_gen.generate(reviews)

        elif choice == '4':
            if not classifier.trained:
                print("No trained model found. Run option 1 first.")
            else:
                print("\nLoad your dataset (option 1) to regenerate the evaluation report.")

        elif choice == '5':
            if not classifier.trained:
                print("Nothing to save. Please train the model first.")
            else:
                classifier.save()

        else:
            print("Invalid choice. Please enter a number from 1 to 6.")

    print("\nExiting Sentiment Analyzer. Goodbye!\n")


if __name__ == '__main__':
    main()
