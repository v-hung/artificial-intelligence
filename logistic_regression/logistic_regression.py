import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(current_dir, 'data', 'train.csv')

df = pd.read_csv(csv_path)

features = ['Gender', 'Age', 'EstimatedSalary']
target = 'Purchased'

data = df[features + [target]].copy()
data = data.dropna()

data['Gender'] = data['Gender'].map({'Male': 1, 'Female': 0})

x = data[features]
y = data[target]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = LogisticRegression().fit(x_train, y_train)

y_pred = model.predict(x_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

input_data = {
    'Gender': 0,
    'Age': 32,
    'EstimatedSalary': 150000
}
input_df = pd.DataFrame([input_data])

predicted  = model.predict(input_df)
print(f"Dự đoán mua: {'Có' if predicted[0] else 'Không'}")