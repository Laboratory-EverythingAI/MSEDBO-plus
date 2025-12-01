# -- coding: utf-8 --
from keras.models import Sequential
from keras.layers import Dense, SimpleRNN
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score, mean_squared_log_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import train_test_split
import random
import numpy as np
from keras.callbacks import ProgbarLogger
random.seed(69)
import os

# 创建文件目录
dirs = 'winewQuality'
if not os.path.exists(dirs):
    os.makedirs(dirs)

import pandas as pd
from sklearn.preprocessing import StandardScaler
# 红酒质量 914个样本 11个特征 1个标签
data = pd.read_csv("../../dataset/WineQT.csv")
x = data.drop("quality", axis = 1)
y = data["quality"].values
scaler = StandardScaler()
x = scaler.fit_transform(x)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 0)

# define the RNN model
model = Sequential()
model.add(SimpleRNN(32, input_shape=(x_train.shape[1], 1)))
model.add(Dense(1))
model.compile(loss = 'mean_squared_error', optimizer = 'adam')

# train the model and record evaluation metrics
mse_list = []
rmse_list = []
mae_list = []
r2_list = []
corr_list = []
bias_list = []

for i in range(1000):
    model.fit(x_train, y_train, epochs=1, batch_size=32, callbacks=[ProgbarLogger()])
    y_train_pred = model.predict(x_train)
    y_test_pred = model.predict(x_test)
    mse = mean_squared_error(y_train, y_train_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_train, y_train_pred)
    r2 = r2_score(y_train, y_train_pred)
    corr = np.corrcoef(y_train, np.ravel(y_train_pred))[0,1]
    bias = np.mean(y_train - y_train_pred)
    mse_list.append(mse)
    rmse_list.append(rmse)
    mae_list.append(mae)
    r2_list.append(r2)
    corr_list.append(corr)
    bias_list.append(bias)

y_train_pred = model.predict(x_train)
# output the evaluation metrics for train and test set
mse_train = mean_squared_error(y_train, y_train_pred)
rmse_train = np.sqrt(mse_train)
mae_train = mean_absolute_error(y_train, y_train_pred)
r2_train = r2_score(y_train, y_train_pred)
corr_train = np.corrcoef(y_train, np.ravel(y_train_pred))[0,1]
bias_train = np.mean(y_train - y_train_pred)
print("Train MSE:", mse_train)
print("Train RMSE:", rmse_train)
print("Train MAE:", mae_train)
print("Train R^2:", r2_train)
print("Train Correlation:", corr_train)
print("Train Bias:", bias_train)

y_test_pred = model.predict(x_test)
mse_test = mean_squared_error(y_test, y_test_pred)
rmse_test = np.sqrt(mse_test)
mae_test = mean_absolute_error(y_test, y_test_pred)
r2_test = r2_score(y_test, y_test_pred)
corr_test = np.corrcoef(y_test, np.ravel(y_test_pred))[0,1]
bias_test = np.mean(y_test - y_test_pred)
print("Test MSE:", mse_test)
print("Test RMSE:", rmse_test)
print("Test MAE:", mae_test)
print("Test R^2:", r2_test)
print("Test Correlation:", corr_test)
print("Test Bias:", bias_test)

model.save(dirs + '/rnn_32_1000_wineQuality.h5')
np.save(dirs + '/mse_list.npy', mse_list)
np.save(dirs + '/rmse_list.npy', rmse_list)
np.save(dirs + '/mae_list.npy', mae_list)
np.save(dirs + '/r2_list.npy', r2_list)
np.save(dirs + '/corr_list.npy', corr_list)
np.save(dirs + '/bias_list.npy', bias_list)

# =====================导出模型=====================
# # -- coding: utf-8 --
#
# from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score, mean_squared_log_error
# import numpy as np
# import random
# from sklearn.model_selection import train_test_split
#
# random.seed(69)
#
# import pandas as pd
# from sklearn.preprocessing import StandardScaler
# # 红酒质量 914个样本 11个特征 1个标签
# data = pd.read_csv("../../dataset/WineQT.csv")
# x = data.drop("quality", axis = ANN_自适应PSO——Diagnosis_iid_2noY_14,34_5_15)
# y = data["quality"].values
# scaler = StandardScaler()
# x = scaler.fit_transform(x)
# x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 0)
#
#
# from keras.models import load_model
# dirs = 'saveModel'
# loaded_model = load_model(dirs + '/rnn_32_1000_wineQuality.h5')
# y_test_pred_loaded = loaded_model.predict(x_test)
# mse_list = np.load(dirs + '/mse_list.npy')
# rmse_list = np.load(dirs + '/rmse_list.npy')
# mae_list = np.load(dirs + '/mae_list.npy')
# r2_list = np.load(dirs + '/r2_list.npy')
# corr_list = np.load(dirs + '/corr_list.npy')
# bias_list = np.load(dirs + '/bias_list.npy')
#
# mse_test_loaded = mean_squared_error(y_test, y_test_pred_loaded)
# rmse_test_loaded = np.sqrt(mse_test_loaded)
# mae_test_loaded = mean_absolute_error(y_test, y_test_pred_loaded)
# r2_test_loaded = r2_score(y_test, y_test_pred_loaded)
# corr_test_loaded = np.corrcoef(y_test, np.ravel(y_test_pred_loaded))[0,ANN_自适应PSO——Diagnosis_iid_2noY_14,34_5_15]
# bias_test_loaded = np.mean(y_test - y_test_pred_loaded)
#
# print("Test MSE:", mse_test_loaded)
# print("Test RMSE:", rmse_test_loaded)
# print("Test MAE:", mae_test_loaded)
# print("Test R^2:", r2_test_loaded)
# print("Test Correlation:", corr_test_loaded)
# print("Test Bias:", bias_test_loaded)
#
# print("MSE List:", mse_list[4999])
# print("RMSE List:", rmse_list[4999])
# print("MAE List:", mae_list[4999])
# print("R^2 List:", r2_list[4999])
# print("Correlation List:", corr_list[4999])
# print("Bias List:", bias_list[4999])
