import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv("house_data.csv")

X = df[["Area", "Bedrooms" , "Age"]]
y = df["Price"]

# splidata
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# train model
model = LinearRegression()
model.fit(X_train,y_train)

# test prediction
y_pred = model.predict(X_test)

# accuracy check
error= mean_absolute_error(y_test, y_pred)
print(f'Model Error: {error:,.2f}')
# check data
print(df.head())

# input and output
X = df[["Area", "Bedrooms", "Age"]]
y = df["Price"]

# model train
model = LinearRegression()
model.fit(X, y)

import joblib
joblib.dump(model, "house_price_model.pkl")
print("Model saved !")

try:
    # user input
    area = float(input("Enter the area: "))
    bedrooms = float(input("Enter the number of bedrooms: "))
    age = float(input("Enter the age of the house: "))

    if area <= 0 or bedrooms <= 0 or age < 0:
        print("Invalid input! Values must be positive.")
    else:
        input_data = pd.DataFrame([[area, bedrooms, age]], columns=["Area", "Bedrooms", "Age"])
        price = model.predict(input_data)
    
        print(f"The predicted price is: ${price[0]:.2f}")

        plt.figure()
        plt.scatter(df["Area"], df["Price"], label="Actual Data")
        plt.scatter(area, price[0], color="red", label="Your prediction")
        plt.plot(df["Area"], model.predict(X), linestyle="--", label="Trend Line")
        plt.xlabel("Area")
        plt.ylabel("Price")
        plt.title("House Price Prediction")
        plt.legend()
        plt.show()

except ValueError:
    print("Invalid input! Please enter numeric values.")

    plt.figure()
    plt.scatter(df["Area"], df["Price"],label ="Actual Data")

    # prediction point
    plt.scatter(area, price[0], color="red", label="Your prediction")

    # line (trend)
    plt.plot(df["Area"], model.predict(X), linestyle="--", label="Trend Line")

    plt.xlabel("Area")
    plt.ylabel("Price")
    plt.title("House Price Prediction (Better Visualization)")
    plt.legend()
    plt.show()

except:
    print("Invalid input! Please enter numeric values.")
