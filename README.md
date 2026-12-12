# Customer Churn Prediction

## About

This is a Machine Learning project where I worked on predicting customer churn using a telecom customer dataset.

The main goal is to identify customers who are likely to leave the company.

## Dataset

- Dataset: Telco Customer Churn
- Total rows: 7043
- Input features: 19
- Target: Churn (Yes/No)

## Tools & Libraries

- Python
- Pandas
- Scikit-learn
- Joblib

## What I Did

- Loaded and explored the dataset.
- Cleaned the data and handled empty values.
- Checked relationships between different features and churn.
- Applied feature scaling and one-hot encoding.
- Trained and compared different ML models.
- Used cross-validation to evaluate model performance.
- Selected Logistic Regression with class balancing.
- Saved the model and tested predictions on new customer data.

## Model Results

| Metric | Score |
|---|---:|
| Precision | 51.68% |
| Recall | 82.57% |
| F1 Score | 63.57% |

I focused more on Recall because the goal was to identify as many customers likely to churn as possible.

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Python file:

```bash
python main.py
```

## Future Plans

I would like to build a simple interface for this project and explore ways to improve the model.

## Author

Riddhi  
BCA Student | Aspiring AI/ML Engineer
