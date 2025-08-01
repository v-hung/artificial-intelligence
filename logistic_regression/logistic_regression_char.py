import pandas as pd
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import os
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(current_dir, 'data', 'train.csv')

df = pd.read_csv(csv_path)

data = df.drop("User ID", axis=1)

data['Gender'] = data['Gender'].map({'Male': 1, 'Female': 0})

x = data[['Age']]
y = data['Purchased']

model = LogisticRegression().fit(x, y)

x_range = np.linspace(x.min(), x.max(), 300).reshape(-1, 1)
y_prob = model.predict_proba(x_range)[:, 1]

plt.figure(figsize=(10, 6))
plt.scatter(x, y, c=y, cmap='bwr', alpha=0.6, label='Dữ liệu thật (0 = Không mua, 1 = Mua)')
plt.plot(x_range, y_prob, color='black', linewidth=2, label='Đường sigmoid dự đoán')
plt.xlabel('Age')
plt.ylabel('Xác suất mua hàng')
plt.title('Khả năng mua hàng theo thu nhập (Logistic Regression)')
plt.legend()
plt.grid(True)
plt.ylim(-0.05, 1.05)
plt.show()
