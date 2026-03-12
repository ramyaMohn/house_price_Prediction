import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,r2_score
import joblib
import mlflow
import mlflow.sklearn

# start mlflow experiment
mlflow.set_experiment("House Price Prediction")

# load dataset
data = pd.read_csv("D:\\house-price\\House Price Prediction Dataset.csv")

# preprocessing
data['Garage'] = data['Garage'].map({'Yes':1,'No':0})

condition_map = {'Poor':1,'Fair':2,'Good':3,'Excellent':4}
data['Condition'] = data['Condition'].map(condition_map)

data = pd.get_dummies(data,columns=['Location'],drop_first=True)

# features and target
x = data.drop(['Id','Price'],axis=1)
y = data['Price']

# split data
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

with mlflow.start_run():

    # model
    model = LinearRegression()

    # training
    model.fit(x_train,y_train)

    # prediction
    preds = model.predict(x_test)

    # evaluation
    mse = mean_squared_error(y_test,preds)
    r2 = r2_score(y_test,preds)

    # log parameters
    mlflow.log_param("model_type","LinearRegression")

    # log metrics
    mlflow.log_metric("MSE",mse)
    mlflow.log_metric("R2",r2)

    # log model
    mlflow.sklearn.log_model(model,"model")

    # save model locally
    joblib.dump(model,"house_price_model.pkl")

    print("Model trained")

    print("Features used:")
    print(model.feature_names_in_)