import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

# LOAD DATASET
data = pd.read_csv("emails.csv")

# FEATURES AND LABELS
X = data["text"]
y = data["label"]

# TEXT VECTORIZATION
vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.3,
    random_state=42
)

# TRAIN MODEL
model = MultinomialNB()
model.fit(X_train, y_train)

# PREDICTIONS
y_pred = model.predict(X_test)

# RESULTS
accuracy = accuracy_score(y_test, y_pred)
matrix = confusion_matrix(y_test, y_pred)

print("=== Phishing Email Detection Model ===")

print("\nModel Accuracy:")
print(round(accuracy * 100, 2), "%")

print("\nConfusion Matrix:")
print(matrix)

# USER INPUT
while True:
    email = input("\nEnter an email message (or type exit): ")

    if email.lower() == "exit":
        break

    email_vector = vectorizer.transform([email])

    prediction = model.predict(email_vector)

    if prediction[0] == "phishing":
        print("Result: PHISHING EMAIL")
    else:
        print("Result: SAFE EMAIL")