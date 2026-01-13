# Email Spam Detection - Classification Project

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# 1️⃣ Load Dataset
data = pd.read_csv("spam.csv")
print("Dataset Loaded Successfully\n")
print(data.head())


# 2️⃣ Split input (X) and output (y)
X_text = data["text"]
y = data["label"]


# 3️⃣ Convert text data into numerical form
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(X_text)


# 4️⃣ Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 5️⃣ Train the Model
model = MultinomialNB()
model.fit(X_train, y_train)


# 6️⃣ Prediction on Test Data
y_pred = model.predict(X_test)


# 7️⃣ Model Evaluation
print("\nModel Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# 8️⃣ Test with New Email (User Input)
while True:
    new_email = input("\nEnter an email text (or type 'exit' to quit): ")

    if new_email.lower() == "exit":
        print("Program Ended.")
        break

    new_email_vec = vectorizer.transform([new_email])
    result = model.predict(new_email_vec)

    if result[0] == 1:
        print("Result: Spam Email 🚫")
    else:
        print("Result: Not Spam Email ✅")
