import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

#load the data
df = pd.read_csv("train.csv")
df.head()

# Shape of dataset
print("Shape:", df.shape)
print(df.columns)
df.info()

#checking missing values and selecting features 
df[['GrLivArea','BedroomAbvGr','FullBath','SalePrice']].isnull().sum()
data = df[['GrLivArea','BedroomAbvGr','FullBath','SalePrice']]
data.head()
data = data.dropna()

X = data[['GrLivArea','BedroomAbvGr','FullBath']]
y = data['SalePrice']

#split test and train 

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


#training
model = LinearRegression()
model.fit(X_train, y_train)


#model parameters
print("Intercept:")
print(model.intercept_)

print()
coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})
print(coefficients)

#predictions
y_pred = model.predict(X_test)
print(y_pred[:10])

#evaluate

#MAE
mae = mean_absolute_error(y_test, y_pred)
print("MAE:", mae)

#MSE
mse = mean_squared_error(y_test, y_pred)
print("MSE:", mse)

#RMS
rmse = np.sqrt(mse)
print("RMSE:", rmse)

#R2
r2 = r2_score(y_test, y_pred)
print("R² Score:", r2)

#PREDICT AND ACTUAL
comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

comparison.head(10)

#SCATTER PLOT
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")
plt.show()

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color='red'
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Prices")

plt.show()


new_house = pd.DataFrame({
    "GrLivArea":[2000],
    "BedroomAbvGr":[3],
    "FullBath":[2]
})

prediction = model.predict(new_house)

print("Predicted House Price: ${:,.2f}".format(prediction[0]))

comparison.to_csv("predictions.csv", index=False)

print("Predictions saved successfully!")