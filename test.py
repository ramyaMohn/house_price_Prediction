import joblib
import numpy as np
model=joblib.load("house_price_model.pkl")
sample_input = np.array([[
    1200,   # Area
    3,      # Bedrooms
    2,      # Bathrooms
    1,      # Floors
    2015,   # YearBuilt
    3,      # Condition (Good)
    1,      # Garage (Yes)
    0,      # Location_Rural
    0,      # Location_Suburban
    1       # Location_Urban
]])
predictions=model.predict(sample_input)
print(predictions)