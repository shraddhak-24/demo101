import numpy as np
from sklearn.linear_model import LinearRegression

X= np.array([[1], [2], [3], [4]])
y = np.array([2, 4, 6, 8])

def test_coefficients():
    model = LinearRegression()
    model.fit(X, y)
    assert round(model.coef_[0], 2) == 2.0
    

def test_intercept():
    model = LinearRegression()
    model.fit(X, y)
    assert round(model.intercept_, 2) == 0.0

def test_predictions():
    model = LinearRegression()
    model.fit(X, y)
    predictions = model.predict(X)
    expected_predictions = np.array([2, 4, 6, 8])
    assert round(predictions[0], 2) == 10.0