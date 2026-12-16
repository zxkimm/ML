import pandas as pd
from sklearn.linear_model import LinearRegression

data = {
    "hours": [1, 2, 3, 4, 5, 6, 7, 8,9,10],
    "score": [40, 48, 55, 62, 68, 77, 83, 90, 91,92]
}
df = pd.DataFrame(data)

X = df[["hours"]]   # feature (input)
y = df["score"]     # target (what we predict)

model = LinearRegression()
model.fit(X, y)     # training

new = pd.DataFrame({"hours": [10]})
print(model.predict(new))   # about 97