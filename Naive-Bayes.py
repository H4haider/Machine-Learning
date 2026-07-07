import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix,f1_score,classification_report


dataset = pd.read_csv("/mushroom_dataset.csv")

X = dataset.drop("class", axis=1)   # Features
y = dataset["class"]                # Target

test_sizes = [0.25, 0.50, 0.70]

for ts in test_sizes:

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=ts,
        random_state=42
    )

    nb = GaussianNB()

    nb.fit(X_train, y_train)

    y_pred = nb.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("Test Size =", ts)
    print("Accuracy =", round(acc,4))
    print("F1 Score =", round(f1,4))
    print("-"*30)

dataset = pd.read_csv("/ford.csv")
pre_col=['transmission','fuelType']

LE=LabelEncoder()
for i in pre_col:
  dataset[i]=LE.fit_transform(dataset[i])
X = dataset.drop("transmission", axis=1)   # Features
y = dataset["transmission"]                # Target labels
# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.2,random_state=42,)

test_sizes = [0.25, 0.50, 0.70]

for ts in test_sizes:

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=ts,
        random_state=42
    )

    nb = GaussianNB()

    nb.fit(X_train, y_train)

    y_pred = nb.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    print("Test Size =", ts)
    print("Accuracy =", round(acc,4))
    print("-"*30)
