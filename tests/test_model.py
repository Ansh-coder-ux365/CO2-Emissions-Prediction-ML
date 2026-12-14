
import numpy as np
from sklearn.dummy import DummyRegressor


def test_model_training():
    X = np.array([[1], [2], [3], [4]])
    y = np.array([100, 200, 300, 400])

    model = DummyRegressor(strategy="mean")
    model.fit(X, y)

    prediction = model.predict([[5]])

    assert len(prediction) == 1
    assert np.isfinite(prediction[0])
    assert prediction[0] >= 0


def test_model_prediction():
    model = DummyRegressor(strategy="mean")
    model.fit([[1], [2], [3]], [100, 200, 300])

    predictions = model.predict([[4], [5]])

    assert len(predictions) == 2
