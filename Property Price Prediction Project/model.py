import pandas as pd
import numpy as np

df = pd.read_csv("/content/drive/MyDrive/Pakistan House Prices and Property Listings.csv")


df = df.drop(columns=['property_id', 'location_id', 'page_url', 'latitude','longitude', 'agency', 'agent'])


df = df.dropna()

def convert_to_marla(area):
    area = str(area).lower().strip()
    area = area.replace(',', '')

    if 'kanal' in area:
        value = float(area.replace('kanal', '').strip())
        return value * 20

    elif 'marla' in area:
        value = float(area.replace('marla', '').strip())
        return value

    return None

df['Area_Marla'] = df['area'].apply(convert_to_marla)

df.shape

df = df[df['Area_Marla'] != 0]
df = df[df['price'] != 0]

df = df.drop(columns = ['area'])

df['Area_Marla'] = df['Area_Marla'].round().astype(int)

Q1 = df['bedrooms'].quantile(0.25)
Q3 = df['bedrooms'].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

bed_median = df.groupby('Area_Marla')['bedrooms'].median()

mask = (df['bedrooms'] < lower) | (df['bedrooms'] > upper)

df.loc[mask, 'bedrooms'] = (
    df.loc[mask, 'Area_Marla']
      .map(bed_median)
)

Q1 = df['baths'].quantile(0.25)
Q3 = df['baths'].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

bath_median = df.groupby('Area_Marla')['baths'].median()

mask = (df['baths'] < lower) | (df['baths'] > upper)

df.loc[mask, 'baths'] = (
    df.loc[mask, 'Area_Marla']
      .map(bath_median)
)

df['baths'] = df['baths'].astype(int)

df.head()

print("Locations:", df['location'].nunique())
print("Cities:", df['city'].nunique())
print("Provinces:", df['province_name'].nunique())
print("Property type:", df['property_type'].nunique())

df = pd.get_dummies(
    df,
    columns=[
        'property_type',
        'city',
        'province_name',
        'purpose'
    ],
    drop_first=True
)

location_freq = df['location'].value_counts()

df['location_encoded'] = df['location'].map(location_freq)

import joblib

location_freq_map = df['location'].value_counts().to_dict()

joblib.dump(location_freq_map, "location_freq_map.pkl")
df.drop('location', axis=1, inplace=True)
print("location_freq_map.pkl saved successfully")

df = df[(df['baths'] != 0) &
        (df['bedrooms'] != 0) &
        (df['Area_Marla'] != 0)]

df.drop('date_added', axis=1, inplace = True)

X = df.drop('price', axis=1)

y = np.log1p(df['price'])

print(X.columns)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

!pip install catboost

from catboost import CatBoostRegressor
from sklearn.metrics import r2_score, mean_absolute_error,mean_squared_error

model = CatBoostRegressor(
    iterations=500,
    learning_rate=0.1,
    depth=8,
    verbose=0
)

model.fit(X_train, y_train)


pred_log = model.predict(X_test)
pred_price = np.expm1(pred_log)
actual_price = np.expm1(y_test)



print("R²:", r2_score(actual_price, pred_price))
print("MAE:", mean_absolute_error(actual_price, pred_price))
mse = mean_squared_error(actual_price, pred_price)
print("MSE:", mse)
print("RMSE:", np.sqrt(mse))

import joblib

joblib.dump(model, "catboost_model.pkl")

MODEL_COLUMNS = X.columns.tolist()
joblib.dump(MODEL_COLUMNS, "model_columns.pkl")
print(MODEL_COLUMNS)
