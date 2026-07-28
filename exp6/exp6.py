import nltk
from nltk.tokenize import word_tokenize
from sklearn.metrics import precision_score, recall_score, f1_score

# Download tokenizer (only first time)
nltk.download('punkt')

# Keywords indicating biomedical relations
keywords = ["treats", "reduces", "controls", "helps"]

# Input sentence
sentence = input("Enter biomedical sentence: ")

# Actual relation (1 = relation exists, 0 = no relation)
actual = int(input("Actual Relation (1/0): "))

# Tokenize sentence
tokens = word_tokenize(sentence.lower())

print("\nTokens:")
print(tokens)

# Predict relation
predicted = 0

for word in tokens:
    if word in keywords:
        predicted = 1
        break

print("\nPredicted Relation:", predicted)

# Evaluation
y_true = [actual]
y_pred = [predicted]

precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

print("\nPerformance Metrics")
print("-------------------")
print("Precision:", precision)
print("Recall   :", recall)
print("F1-Score :", f1)