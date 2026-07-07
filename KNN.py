import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix,f1_score,classification_report

df = pd.read_csv("mushroom_dataset.csv")

X = df.drop("class", axis=1)   # Features
y = df["class"]                # Target labels

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.2,random_state=42,)

# K values
k_values = [3, 5, 7, 11]

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)

    y_pred = knn.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"K = {k}")
    print(f"Accuracy = {acc:.4f}")
    print(f"F1 Score = {f1:.4f}")
    print("-" * 30)

dataset = pd.read_csv("ford.csv")

pre_col=['transmission','fuelType']
LE=LabelEncoder()
for i in pre_col:
  dataset[i]=LE.fit_transform(dataset[i])
X = dataset.drop("transmission", axis=1)   # Features
y = dataset["transmission"]                # Target labels

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.2,random_state=42,)

k_values = [7, 9, 11, 13]

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)

    y_pred = knn.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"K = {k}")
    print(f"Accuracy = {acc:.4f}")
    print(f"F1 Score = {f1:.4f}")
    print("-"*30)
