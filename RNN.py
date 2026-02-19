import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
#from google.colab import files

# Upload the file from your local system
#uploaded = files.upload()
#select Diesel_Price_Train.csv to load, get this file from GitHub
dataset_train=pd.read_csv('Diesel_price_train.csv')
training_set=dataset_train.iloc[:, 1:2].values

# Feature scaling
from sklearn.preprocessing import MinMaxScaler
sc=MinMaxScaler(feature_range=(0,1))
training_set_scaled=sc.fit_transform(training_set)

x_train=[]
y_train=[]
for i in range(120, 5299):
    x_train.append(training_set_scaled[i-120:i,0])
    y_train.append(training_set_scaled[i, 0])
x_train,y_train=np.array(x_train),np.array(y_train)

# Reshaping
x_train=np.reshape(x_train, (x_train.shape[0], x_train.shape[1],1))

# Part 2—Building the RNN
# Importing the Keras libraries and packages
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import LSTM
from keras.layers import Dropout
# Initializing the RNN
regressor = Sequential()
# Adding the first LSTM layers and some dropout regularization
regressor.add(LSTM(units=50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
regressor.add(Dropout(0.2))

# Adding a second LSTM layer and some dropout regularization
regressor.add(LSTM(units=50,return_sequences=True))
regressor.add(Dropout(0.2))

# Adding a third LSTM layer and some dropout regularization
regressor.add(LSTM( units=50, return_sequences=True))
regressor.add(Dropout(0.2))

# Adding a fourth LSTM layers and some dropout regularization
regressor.add(LSTM(units=50, return_sequences=False))
regressor.add(Dropout( 0.2))

# Adding the output layer
regressor.add(Dense(units=1))
# Compiling the RNN
regressor.compile(optimizer='adam',loss='mean_squared_error')
# Fitting the RNN to the training set
regressor.fit (x_train, y_train, epochs=100, batch_size=32)
#from google.colab import files

# Upload the file from your local system
#uploaded = files.upload()
#select Diesel_Price_Test.csv to load
# Part 3—Making the predictions and visualizing the results
# getting the real diesel price
dataset_test=pd.read_csv('Diesel_Price_Test.csv')
diesel_price=dataset_test.iloc[:, 1:2].values

# Getting the predicted diesel price
dataset_total=pd.concat((dataset_train['Delhi Diesel Price'], dataset_test['Delhi Diesel Price']), axis=0)
inputs=dataset_total[len(dataset_total)-len(dataset_test)-120:].values
inputs=inputs.reshape(-1,1)
inputs=sc.transform(inputs)
# Creating desired 3D structure for test data
x_test=[]
for i in range(120, 200):
    x_test.append(inputs[i-120:i, 0])

# Converting x_test to array and creating 3D structure
x_test=np.array(x_test)
x_test=np.reshape(x_test, (x_test.shape[0], x_test.shape[1],1))
# Making the predictions
predicted_diesel_price=regressor.predict(x_test)
predicted_diesel_price=sc.inverse_transform(predicted_diesel_price)
# Visualizing the results
plt.plot(diesel_price, color='red',label='Real Diesel Price')
plt.plot(predicted_diesel_price, color='blue',label='Predicted Diesel Price')
plt.title('Diesel Predictions 120 TS')
plt.xlabel('Time')
plt.ylabel('Diesel Price')
plt.legend()
plt.savefig('DieselTS', dpi=2500)
plt.show()