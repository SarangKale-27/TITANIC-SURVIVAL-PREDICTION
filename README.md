# Titanic Survival Prediction

This project analyzes the Titanic dataset and builds a machine learning model to predict whether a passenger survived.

## Project Summary

- Dataset used: `Titanic-Dataset.csv`
- Main notebook: `Titanic.ipynb`
- Reproducible script: `titanic_analysis.py`
- Task type: Binary classification
- Current model accuracy: about `80.45%`

## What This Project Covers

- Data loading and structure checking
- Missing value analysis
- Data cleaning and feature selection
- Exploratory data analysis with charts
- Machine learning with logistic regression
- Model evaluation using accuracy, confusion matrix, and classification report
- A sample passenger survival prediction

## Key Insights

- Female passengers had a higher survival rate than male passengers.
- First-class passengers were more likely to survive.
- Passenger class and gender are strong predictors of survival.
- Proper preprocessing improves the reliability of the model.

## Files

- `Titanic-Dataset.csv`: Source dataset
- `Titanic.ipynb`: Presentation-ready notebook
- `titanic_analysis.py`: Script version of the full workflow
- `requirements.txt`: Project dependencies

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Python script:

```bash
python titanic_analysis.py
```

Open the notebook:

```bash
jupyter notebook Titanic.ipynb
```

## Presentation Talking Points

- Explain the problem statement clearly: predicting survival on the Titanic
- Show the missing value summary and why `Cabin` was dropped
- Highlight the visualizations for survival by gender and class
- Describe the preprocessing pipeline for numeric and categorical data
- Present the model accuracy and explain the confusion matrix
- Finish with the sample passenger prediction to show practical use
