# Spam Mail Detector

A text classifier that distinguishes spam from legitimate ("ham") SMS messages using TF-IDF and machine learning.

## Overview
- **Dataset:** [SMS Spam Collection (UCI)](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) — 5,572 labeled messages
- **Preprocessing:** lowercasing, punctuation/number removal, stopword removal
- **Feature extraction:** TF-IDF (3,000 features)
- **Models:** Multinomial Naive Bayes, Logistic Regression (balanced class weights)

## Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Naive Bayes | 97.22% | 0.992 | 0.799 | 0.885 |
| Logistic Regression | 97.94% | 0.926 | 0.919 | 0.923 |

## Confusion Matrix (Logistic Regression)
![Confusion Matrix](confusion_matrix.png)

## How to run
1. Install dependencies:
```
    pip install pandas scikit-learn nltk matplotlib
```

2. Download the [SMS Spam Collection dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) and place `SMSSpamCollection` in this folder
3. Run:
```
    python spam_detector.py
```

## Skills demonstrated
Text preprocessing, TF-IDF feature extraction, binary classification, model evaluation (accuracy/precision/recall/F1), handling class imbalance
 