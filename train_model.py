import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib
data=pd.read_csv("D:\\house-price\\House Price Prediction Dataset.csv")
data['Garage']=data['Garage'].map({'Yes':1,'No':0})
condition_map={'Poor':1,'Fair':2,'Good':3,'Excellent':4}
data['Condition']=data['Condition'].map(condition_map)
data=pd.get_dummies(data,columns=['Location'],drop_first=True)

x=data.drop(['Id','Price'],axis=1)
y=data['Price']
model=LinearRegression()
model.fit(x,y)
joblib.dump(model,"house_price_model.pkl")
print("Model trained")
print(model.feature_names_in_)

