import numpy as np
from sklearn.datasets import load_boston
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import Dense, Conv1D, MaxPooling1D, Flatten
from keras.optimizers import Adam
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_squared_log_error, explained_variance_score
import random
import os
random.seed(69)

# 创建文件目录
dirs = 'saveModel'
if not os.path.exists(dirs):
    os.makedirs(dirs)

# 波士顿房价数据集 404个样本 13个特征 1个标签
from sklearn.datasets import load_boston
from sklearn.preprocessing import StandardScaler
data = load_boston()
x = data.data  # 输入数据
# 标准化
scaler = StandardScaler()
x = scaler.fit_transform(x)
y = data.target  # 标签
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)
x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

# initialize CNN model
model = Sequential()
model.add(Conv1D(32, kernel_size=3, input_shape=(x_train.shape[1],1), activation='relu'))
model.add(MaxPooling1D(pool_size=2))
model.add(Flatten())
model.add(Dense(16, activation='relu'))
model.add(Dense(1))
model.compile(optimizer=Adam(), loss='mse')

# train the model and record evaluation metrics
mse_list = []
rmse_list = []
mae_list = []
r2_list = []
corr_list = []
bias_list = []

for i in range(2):
    model.fit(x_train, y_train, epochs=1, batch_size=32)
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

model.save(dirs + "/bosten/cnn_32_16_10000_bosten.h5")
np.save(dirs + "/bosten/mse_list.npy", mse_list)
np.save(dirs + "/bosten/rmse_list.npy", rmse_list)
np.save(dirs + "/bosten/mae_list.npy", mae_list)
np.save(dirs + "/bosten/r2_list.npy", r2_list)
np.save(dirs + "/bosten/corr_list.npy", corr_list)
np.save(dirs + "/bosten/bias_list.npy", bias_list)