# ----------------------------------------------------------------------------
# NEWS CLASSIFICATION MODEL
# ----------------------------------------------------------------------------
# This script trains a machine learning model to classify news articles
# into different categories using text features and logistic regression.
# ----------------------------------------------------------------------------

# Import necessary libraries for data manipulation and machine learning
import pandas as pd
from scipy.sparse import hstack, csr_matrix, vstack

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import MaxAbsScaler

# Set a random seed so that results are reproducible (same results every run)
RANDOM_STATE = 42

# ----------------------------------------------------------------------------
# STEP 1: LOAD THE DATASET
# ----------------------------------------------------------------------------
# Read the CSV file containing news articles and their labels
# If the file doesn't exist, print an error message and stop the program
try:
    df = pd.read_csv("20_Newsgroups.csv")
except FileNotFoundError:
    print("Error: '20_Newsgroups.csv' not found.")
    print("Please make sure the file is in the same directory as this script.")
    exit()

# ----------------------------------------------------------------------------
# STEP 2: PREPARE THE TEXT DATA
# ----------------------------------------------------------------------------
# Convert the text column to string type (in case some entries are not strings)
df['text'] = df['text'].astype(str)

# ----------------------------------------------------------------------------
# STEP 3: CREATE MANUAL FEATURES FROM THE TEXT
# ----------------------------------------------------------------------------
# Create two simple features that might help the model:
# 1. text_length: How many characters are in each article
# 2. punct_count: How many punctuation marks are in each article
df['text_length'] = df['text'].apply(len)
df['punct_count'] = df['text'].str.count(r'[!@#$%^&*(),.?":{}|<>]')

print("Created manual features from raw text: 'text_length' and 'punct_count'.")

# ----------------------------------------------------------------------------
# STEP 4: SPLIT DATA INTO TRAIN, DEV, AND TEST SETS
# ----------------------------------------------------------------------------
# Split the data into three parts:
# - Train set (80%): Used to train the model
# - Dev set (10%): Used to check how well the model is doing during development
# - Test set (10%): Used only at the end to get final performance metrics
# 
# We use 'stratify' to make sure each set has the same proportion of each label
# (e.g., if 20% of data is "sports", then 20% of train, dev, and test are "sports")

# First, split off the test set (10% of all data)
X_train_dev, X_test, y_train_dev, y_test = train_test_split(
    df, df['label'],
    test_size=0.1,
    random_state=RANDOM_STATE,
    stratify=df['label']
)

# Then, split the remaining 90% into train (80% of all) and dev (10% of all)
X_train, X_dev, y_train, y_dev = train_test_split(
    X_train_dev, y_train_dev,
    test_size=(0.1 / 0.9),  # This gives us 10% of the original data for dev
    random_state=RANDOM_STATE,
    stratify=y_train_dev
)

# ----------------------------------------------------------------------------
# STEP 5: CREATE TEXT FEATURES USING TF-IDF
# ----------------------------------------------------------------------------
# TF-IDF converts text into numbers that represent how important words are
# We create two types of TF-IDF features:

# Word-level TF-IDF: Looks at individual words and pairs of words
# - ngram_range=(1,2): Uses single words and word pairs (e.g., "machine learning")
# - max_features=20000: Only keeps the 20,000 most important word features
# - min_df=2: Ignores words that appear in fewer than 2 documents
# - stop_words='english': Removes common words like "the", "and", "is"
word_tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=20000,
    min_df=2,
    stop_words='english'
)

# Character-level TF-IDF: Looks at sequences of 3-5 characters
# - analyzer='char': Analyzes character sequences instead of words
# - ngram_range=(3,5): Uses 3, 4, and 5 character sequences (e.g., "ing", "tion")
# - max_features=15000: Only keeps the 15,000 most important character features
# - min_df=3: Ignores character sequences that appear in fewer than 3 documents
char_tfidf = TfidfVectorizer(
    analyzer='char',
    ngram_range=(3, 5),
    max_features=15000,
    min_df=3
)

# Fit the TF-IDF vectorizers on the training data (learn what words/characters are important)
# Then transform all three sets (train, dev, test) into feature matrices
X_train_word_tfidf = word_tfidf.fit_transform(X_train['text'])
X_train_char_tfidf = char_tfidf.fit_transform(X_train['text'])

X_dev_word_tfidf = word_tfidf.transform(X_dev['text'])
X_dev_char_tfidf = char_tfidf.transform(X_dev['text'])

X_test_word_tfidf = word_tfidf.transform(X_test['text'])
X_test_char_tfidf = char_tfidf.transform(X_test['text'])

# ----------------------------------------------------------------------------
# STEP 6: SCALE THE MANUAL FEATURES
# ----------------------------------------------------------------------------
# The manual features (text_length and punct_count) have very different scales
# than the TF-IDF features. We scale them so they're on a similar scale.
# MaxAbsScaler scales each feature to be between -1 and 1 based on the maximum, 0,1 in this case as explained
# in the report.
# absolute value in the training data.

manual_scaler = MaxAbsScaler()

# Fit the scaler on training data, then transform all three sets
# Convert to sparse matrix format to match the TF-IDF features
X_train_manual = csr_matrix(manual_scaler.fit_transform(X_train[['text_length', 'punct_count']].values))
X_dev_manual = csr_matrix(manual_scaler.transform(X_dev[['text_length', 'punct_count']].values))
X_test_manual = csr_matrix(manual_scaler.transform(X_test[['text_length', 'punct_count']].values))

# ----------------------------------------------------------------------------
# STEP 7: COMBINE ALL FEATURES TOGETHER
# ----------------------------------------------------------------------------
# Stack all three types of features horizontally (side by side):
# - Word TF-IDF features
# - Character TF-IDF features  
# - Manual features (text_length and punct_count)
X_train_features = hstack([X_train_word_tfidf, X_train_char_tfidf, X_train_manual])
X_dev_features = hstack([X_dev_word_tfidf, X_dev_char_tfidf, X_dev_manual])
X_test_features = hstack([X_test_word_tfidf, X_test_char_tfidf, X_test_manual])

# ----------------------------------------------------------------------------
# STEP 8: SET UP THE MACHINE LEARNING PIPELINE
# ----------------------------------------------------------------------------
# A pipeline is a sequence of steps that happen in order:
# 1. SelectKBest: Selects the K most important features using chi-squared test
# 2. LogisticRegression: The actual classification model that makes predictions
#
# class_weight='balanced': Automatically adjusts for imbalanced classes
# (if some news categories have more examples than others)
pipeline = Pipeline([
    ('select', SelectKBest(score_func=chi2)),
    ('model', LogisticRegression(
        random_state=RANDOM_STATE,
        max_iter=1000,
        solver='lbfgs',
        class_weight='balanced'
    ))
])

# ----------------------------------------------------------------------------
# STEP 9: SET UP GRID SEARCH TO FIND BEST HYPERPARAMETERS
# ----------------------------------------------------------------------------
# We need to find the best values for:
# - select__k: How many features to keep (15000 or 25000)
# - model__C: How much to regularize the model (1.0, 1.5, or 2.0)
# 
# GridSearchCV will try all combinations and pick the best one using cross-validation
param_grid = {
    'select__k': [15000, 25000],
    'model__C': [1.0, 1.5, 2.0]
}

# Use 5-fold cross-validation: split training data into 5 parts,
# train on 4 parts, test on 1 part, repeat 5 times
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Create the grid search object
# - scoring='f1_macro': Use F1-macro score to evaluate models
# - verbose=1: Print progress during grid search
# - n_jobs=-1: Use all available CPU cores to speed things up
grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv,
    scoring='f1_macro',
    verbose=1,
    n_jobs=-1
)

# ----------------------------------------------------------------------------
# STEP 10: TRAIN THE MODEL WITH GRID SEARCH
# ----------------------------------------------------------------------------
# Find the best hyperparameters by trying all combinations on the training data
grid_search.fit(X_train_features, y_train)

# ----------------------------------------------------------------------------
# STEP 11: EVALUATE THE BEST MODEL ON THE DEV SET
# ----------------------------------------------------------------------------
# Get the best model found by grid search and test it on the dev set
best_model = grid_search.best_estimator_
y_dev_pred = best_model.predict(X_dev_features)
dev_accuracy = accuracy_score(y_dev, y_dev_pred)

print(f"\nAccuracy on DEV set: {dev_accuracy:.4f}")

# ----------------------------------------------------------------------------
# STEP 12: RETRAIN FINAL MODEL ON ALL AVAILABLE DATA (TRAIN + DEV)
# ----------------------------------------------------------------------------
# Combine train and dev sets to have more data for the final model
# This gives us the best possible model for the final test
X_train_dev_features = vstack([X_train_features, X_dev_features])
y_train_dev = pd.concat([y_train, y_dev])

# Get a fresh copy of the best model and train it on all data
final_model = grid_search.best_estimator_
final_model.fit(X_train_dev_features, y_train_dev)

# ----------------------------------------------------------------------------
# STEP 13: EVALUATE FINAL MODEL ON TEST SET
# ----------------------------------------------------------------------------
# Make predictions on the test set (data the model has never seen)
y_test_pred = final_model.predict(X_test_features)

# Calculate accuracy and generate a detailed classification report
test_accuracy = accuracy_score(y_test, y_test_pred)
test_report = classification_report(y_test, y_test_pred, digits=4)

# ----------------------------------------------------------------------------
# STEP 14: PRINT FINAL RESULTS
# ----------------------------------------------------------------------------
print("\n" + "-"*50)
print("     FINAL TEST SET RESULTS     ")
print("-"*50)
print(f"\nFinal Test Accuracy: {test_accuracy:.4f}\n")

print("--- Final Classification Report ---")
print(test_report)