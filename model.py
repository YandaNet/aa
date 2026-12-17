import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

tasks_data = np.array([
    [1], [2], [3], [4], [5], [6], [7],
    [8], [9], [10], [11], [12], [13], [14]
])
passed_target = np.array([
    0, 0, 0, 0, 0, 1, 0,
    1, 1, 1, 1, 1, 1, 1
])

features_train, features_test, labels_train, labels_test = train_test_split(
    tasks_data,
    passed_target,
    test_size=0.25,
    random_state=101
)

tree_clf = DecisionTreeClassifier(max_depth=2, random_state=101)
tree_clf.fit(features_train, labels_train)

train_preds = tree_clf.predict(features_train)
test_preds = tree_clf.predict(features_test)

print(f"Точність (train): {accuracy_score(labels_train, train_preds):.2f}")
print(f"Точність (test):  {accuracy_score(labels_test, test_preds):.2f}")

sample_tasks = np.array([[5]])
result = tree_clf.predict(sample_tasks)[0]

verdict = "отримає оцінку" if result == 1 else "не отримає оцінку"
print(f"Якщо виконано {sample_tasks[0][0]} завдань, студент {verdict}.")