# Project Requirements

This document outlines the software and system requirements needed to run the Customer Review Sentiment Analyzer.

## System Requirements
- **Operating System:** Windows 10/11, macOS, or Linux
- **Python:** Version 3.8 or higher

## Python Libraries (Dependencies)
The project relies on the following key Python libraries. You can install all of them at once using the `requirements.txt` file.

### 1. Machine Learning & Data Processing
- **`scikit-learn`**: Used for the TF-IDF Vectorizer and the Logistic Regression model.
- **`pandas`**: Used for loading, exploring, and manipulating the review dataset.
- **`numpy`**: Used for numerical computations.
- **`nltk` (Natural Language Toolkit)**: Used for text preprocessing tasks like removing stop words and tokenizing sentences.

### 2. Web Application
- **`Flask`**: A lightweight web framework used to build the user interface and serve the trained machine learning model.

### 3. Development Tools
- **`jupyter`**: Required to open and run the `.ipynb` notebook for data exploration and model training.

## Installation Command
To install all necessary packages in your virtual environment, run:
```bash
pip install -r requirements.txt
```
