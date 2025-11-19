# 20 Newsgroups Classification Coursework

This repository contains a machine learning pipeline for classifying news articles into six different categories using text features and logistic regression.

## Project Overview

This project implements a news classification system that:
- Uses **TF-IDF features** at both word and character levels
- Creates **manual features** (text length and punctuation count)
- Employs **feature selection** using chi-squared test
- Trains a **Logistic Regression** classifier with balanced class weights
- Uses **Grid Search** with cross-validation to find optimal hyperparameters

### Results

Based on the implementation, the model achieves:
- **Dev Set Accuracy**: ~91.52%
- **Test Set Accuracy**: ~88.60%
- **Macro F1-Score**: ~88.87%

## Dataset Format

The script expects a CSV file named `20_Newsgroups.csv` with two columns:
- `text`: Raw news article text
- `label`: Categorical label (e.g., `class-1`, `class-2`, ..., `class-6`)

The dataset is automatically split into:
- **Train set (80%)**: Used for training the model
- **Dev set (10%)**: Used for model evaluation during development
- **Test set (10%)**: Used only at the end for final performance metrics

## Features

### 1. Word-Level TF-IDF Features
- Analyzes individual words and word pairs (1-grams and 2-grams)
- Maximum 20,000 features
- Removes English stop words
- Filters out words appearing in fewer than 2 documents

### 2. Character-Level TF-IDF Features
- Analyzes character sequences of 3-5 characters
- Maximum 15,000 features
- Filters out character sequences appearing in fewer than 3 documents

### 3. Manual Features
- `text_length`: Number of characters in each article
- `punct_count`: Number of punctuation marks in each article
- Scaled using MaxAbsScaler to match TF-IDF feature scales

### 4. Model Pipeline
- **Feature Selection**: SelectKBest with chi-squared test (selects 15,000 or 25,000 best features)
- **Classifier**: Logistic Regression with:
  - Balanced class weights (handles imbalanced classes)
  - L-BFGS solver
  - Regularization parameter C (tested values: 1.0, 1.5, 2.0)

## Installation

### Prerequisites

- Python 3.7 or higher
- pip (Python package installer)

### Step 1: Clone or Download the Repository

Make sure you have the following files in your working directory:
- `news_classification.py`
- `20_Newsgroups.csv`
- `requirements.txt`

### Step 2: Create a Virtual Environment (Recommended)

#### On Linux/macOS:

```bash
# Create a virtual environment
python3 -m venv .venv

# Activate the virtual environment
source .venv/bin/activate
```

#### On Windows (Command Prompt):

```cmd
# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
.venv\Scripts\activate
```

#### On Windows (PowerShell):

```powershell
# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
.venv\Scripts\Activate.ps1
```

**Note for Windows PowerShell**: If you get an execution policy error, run:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Step 3: Install Dependencies

```bash
# Upgrade pip to the latest version
pip install --upgrade pip

# Install required packages
pip install -r requirements.txt
```

This will install:
- `numpy` (>=1.24)
- `pandas` (>=1.5)
- `scikit-learn` (>=1.3)
- `scipy` (>=1.10)

## Running the Script

### On Linux/macOS:

```bash
# Make sure you're in the project directory and virtual environment is activated
python3 news_classification.py
```

### On Windows:

```cmd
# Make sure you're in the project directory and virtual environment is activated
python news_classification.py
```

### What Happens When You Run It

1. **Data Loading**: The script loads `20_Newsgroups.csv`
2. **Feature Creation**: Creates manual features (text length and punctuation count)
3. **TF-IDF Processing**: Generates word and character-level TF-IDF features
4. **Feature Scaling**: Scales manual features to match TF-IDF scales
5. **Grid Search**: Tests 6 different hyperparameter combinations using 5-fold cross-validation
6. **Model Evaluation**: Evaluates the best model on dev set
7. **Final Training**: Retrains on train+dev data and evaluates on test set
8. **Results Display**: Prints dev set accuracy and detailed test set classification report

### Expected Output

The script will print:
1. A message confirming manual features were created
2. Progress updates during grid search (30 fits total: 5 folds × 6 parameter combinations)
3. Dev set accuracy
4. Final test set results including:
   - Overall accuracy
   - Detailed classification report with precision, recall, and F1-score for each class

Example output:
```
Created manual features from raw text: 'text_length' and 'punct_count'.
Fitting 5 folds for each of 6 candidates, totalling 30 fits

Accuracy on DEV set: 0.9152

--------------------------------------------------
     FINAL TEST SET RESULTS     
--------------------------------------------------

Final Test Accuracy: 0.8860

--- Final Classification Report ---
              precision    recall  f1-score   support

     class-1     0.9792    0.9792    0.9792        48
     class-2     0.8095    0.8644    0.8361        59
     ...
```

## Troubleshooting

### File Not Found Error

If you see:
```
Error: '20_Newsgroups.csv' not found.
```

**Solution**: Make sure `20_Newsgroups.csv` is in the same directory as `news_classification.py`

### Import Errors

If you get import errors like `ModuleNotFoundError`:

**Solution**: 
1. Make sure your virtual environment is activated
2. Reinstall dependencies: `pip install -r requirements.txt`

### Memory Issues

If the script runs out of memory:

**Solution**: 
- Close other applications
- Reduce `max_features` in the TF-IDF vectorizers (lines 92 and 105)
- Reduce `select__k` values in the parameter grid (line 176)

### Slow Execution

The grid search can take several minutes depending on your hardware:

**Solution**: 
- The script uses all CPU cores by default (`n_jobs=-1`)
- Be patient - it's testing 30 different model configurations
- You can reduce `n_splits` in StratifiedKFold (line 182) to speed up, but this may reduce model quality

## Project Structure

```
NLP Coursework/
├── news_classification.py    # Main training and evaluation script
├── 20_Newsgroups.csv         # Dataset file
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Key Implementation Details

- **Reproducibility**: Uses `random_state=42` throughout for consistent results
- **Stratified Splitting**: Ensures each split maintains the same class distribution
- **Feature Scaling**: Manual features are scaled using MaxAbsScaler to [0,1] range in this case even when it usually scales to [-1,1].
- **Class Balancing**: Logistic Regression uses `class_weight='balanced'` to handle imbalanced classes
- **Cross-Validation**: 5-fold stratified cross-validation for robust hyperparameter selection
- **Evaluation Metric**: F1-macro score for grid search (considers all classes equally)

## License

This project is part of an NLP coursework assignment.
