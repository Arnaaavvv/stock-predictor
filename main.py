import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pandas_datareader as data
import streamlit as st
from keras.models import load_model
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler

start = '2010-01-01'
end = '2025-12-31'

st.title('Apple Stock Predictor')

df = yf.download('AAPL', start=start, end=end)

st.subheader('Data from 2010 - 2025')
st.write(df.describe())


st.subheader('Closing Price vs Time Chart with 100 Moving Average and 200 Moving Average')
MA100 = df['Close'].rolling(100).mean()
MA200 = df['Close'].rolling(200).mean()
fig=plt.figure(figsize=(12,6))
plt.plot(MA100,'r')
plt.plot(MA200,'g')
plt.plot(df.Close,'b')
st.pyplot(fig)

data_train = pd.DataFrame(df['Close'][:int(df.shape[0]*0.70)])
data_test = pd.DataFrame(df['Close'][int(df.shape[0]*0.70):])

scaler = MinMaxScaler(feature_range=(0,1))
data_train_transformed = scaler.fit_transform(data_train)

model = load_model('keras_model.keras')

prev_100_days = data_train.tail(100)
final_df = pd.concat([prev_100_days, data_test], ignore_index=True)
input_data = scaler.fit_transform(final_df)

X_test = []
y_test = []

for i in range(100, input_data.shape[0]):
  X_test.append(input_data[i-100:i])
  y_test.append(input_data[i,0])
  
X_test,y_test = np.array(X_test), np.array(y_test)

y_pred = model.predict(X_test)
scale_value = 1/scaler.scale_[0]
y_pred = y_pred*scale_value
y_test = y_test*scale_value

st.subheader('Predicted Price vs Original Price')
fig2 = plt.figure(figsize=(12, 8))
plt.plot(y_test, 'b', label='Original Price')
plt.plot(y_pred, 'r', label='Predicted Price')
plt.xlabel('Time')
plt.ylabel('Price($)')
plt.title('Corrected Predicted vs. Original Price on Test Set')
plt.legend()
st.pyplot(fig2)