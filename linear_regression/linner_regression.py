import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error, r2_score
import matplotlib.pyplot as plt
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(current_dir, 'data', 'train.csv')

df = pd.read_csv(csv_path)

features = ['OverallQual', 'OverallCond', 'YearBuilt', 'YearRemodAdd',
    'GrLivArea', 'TotalBsmtSF', '1stFlrSF', '2ndFlrSF',
    'FullBath', 'HalfBath', 'BsmtFullBath', 'BedroomAbvGr',
    'KitchenQual', 'GarageCars', 'GarageArea',
    'Fireplaces', 'FireplaceQu', 'CentralAir', 'HeatingQC',
    'LotArea', 'LotFrontage', 'Neighborhood'
]
# features = ['GrLivArea']
target = 'SalePrice'

data = df[features + ['SalePrice']].copy()
data = data.dropna()

# x = df[features]
x = pd.get_dummies(data[features], drop_first=True)
y = data[target]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = LinearRegression().fit(x_train, y_train)

y_pred = model.predict(x_test)

print("R² score:", r2_score(y_test, y_pred)) 
print("RMSE:", root_mean_squared_error(y_test, y_pred)) 

# model2 = LinearRegression().fit(data[['GrLivArea']], y)

# input_data = {
#     'GrLivArea': 3000
# }
# input_df = pd.DataFrame([input_data]) 

# predicted_price = model2.predict(input_df)
# print(f"Giá nhà dự đoán: {predicted_price[0]:,.0f} USD")