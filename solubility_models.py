import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor


df = pd.read_csv('https://raw.githubusercontent.com/dataprofessor/data/refs/heads/master/delaney_solubility_with_descriptors.csv')


# data preparation

y = df['logS']

x = df.drop('logS', axis =1 ) 
# axis = 1 means it will allow the drop function to work with the data as column mode

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=100) 

 
lr =LinearRegression()
lr.fit(x_train,y_train)


y_lr_train_pred = lr.predict(x_train)
y_lr_test_pred = lr.predict(x_test)


# model performance

lr_train_mse = mean_squared_error (y_train, y_lr_train_pred)
lr_train_r2 = r2_score(y_train, y_lr_train_pred)

lr_test_mse = mean_squared_error (y_test, y_lr_test_pred)
lr_test_r2 = r2_score(y_test, y_lr_test_pred)

print ("LR MSE (Train) :", lr_train_mse)
print ("LR R2 (Train) :", lr_train_r2)
print ("LR MSE (Test) :", lr_test_mse)
print ("LR R2 (Test) :", lr_test_r2)

lr_results = pd.DataFrame(['Linear Regression', lr_train_mse, lr_train_r2, lr_test_mse, lr_test_r2]).transpose()
lr_results.columns = ['Method','Training MSE', 'Training R2', 'Testing MSE', 'Testing R2']


# Random Forest 
# we are using Regressor because the y value is a quantitative value so we are are building a regression model
# if categorical we use Classifier

rf = RandomForestRegressor(max_depth=2, random_state=100)
rf.fit(x_train,y_train)

y_rf_train_pred = rf.predict(x_train)
y_rf_test_pred = rf.predict(x_test)


rf_train_mse = mean_squared_error (y_train, y_rf_train_pred)
rf_train_r2 = r2_score(y_train, y_rf_train_pred)

rf_test_mse = mean_squared_error (y_test, y_rf_test_pred)
rf_test_r2 = r2_score(y_test, y_rf_test_pred)

rf_results = pd.DataFrame(['Random Forest', rf_train_mse, rf_train_r2, rf_test_mse, rf_test_r2]).transpose()
rf_results.columns = ['Method','Training MSE', 'Training R2', 'Testing MSE', 'Testing R2']


# model comparison

df_models = pd.concat([lr_results,rf_results], axis = 0)
print(df_models)
