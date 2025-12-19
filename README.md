# Personal Expense Classifier

This is an end-to-end ML project to classify personal expenses into categories using expense description.

## Features
- TF-IDF vectorization for text
- Logistic Regression model
- Flask API for real-time prediction
- Comparison with Naive Bayes (optional)

## Dataset
- Synthetic dataset: `synthetic_expense_data_realistic.csv`
- 1000+ transactions with columns: Transaction_ID, Date, Amount, Description, Merchant, Category

## How to Run

1. Train the model:
```bash
python train_model.py
