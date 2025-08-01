import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(current_dir, 'data', 'train.csv')

df = pd.read_csv(csv_path)

data = df.drop("Id", axis=1)

x = data[['GrLivArea']]
y = data['SalePrice']

model = LinearRegression().fit(data[['GrLivArea']], y)

input_data = {
    'GrLivArea': 3000
}
input_df = pd.DataFrame([input_data]) 

predicted_price = model.predict(input_df)
print(f"Giá nhà dự đoán: {predicted_price[0]:,.0f} USD")

plt.figure(figsize=(10, 6))
plt.scatter(data['GrLivArea'], y, alpha=0.4, label='Dữ liệu thật')
plt.plot(data['GrLivArea'], model.predict(data[['GrLivArea']]), color='red', label='Hồi quy tuyến tính')
plt.xlabel('Diện tích sử dụng (GrLivArea)')
plt.ylabel('Giá nhà (SalePrice)')
plt.title('Giá nhà theo diện tích sử dụng')
plt.legend()
plt.grid(True)
plt.show()

