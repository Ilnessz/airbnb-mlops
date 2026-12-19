import pytest
import numpy as np
import pandas as pd
import pickle
from train import build_pipeline

@pytest.fixture
def airbnb_model():
    X = pd.DataFrame({
        'latitude': [51.50, 51.51, 51.52, 51.53],
        'longitude': [-0.12, -0.13, -0.14, -0.15],
        'accommodates': [2, 4, 2, 3],
        'bathrooms': [1, 2, np.nan, 1],
        'bedrooms': [1, 2, 1, np.nan],
        'beds': [1, 3, 1, 2],
        'minimum_nights': [2, 3, 1, 2],
        'neighbourhood_cleansed': [
            'Westminster', 'Camden', 'Camden', 'Westminster'],
        'property_type':[
            'Entire rental unit', 'Entire rental unit',
            'Private room in rental unit', 'Entire rental unit'],
	    'room_type':['Entire home/apt','Entire home/apt',
            'Private room','Entire home/apt']})

    y=pd.Series([150,250,80,180])

    model=build_pipeline(X)
    model.fit(X,y)

    return model,X


def test_pipeline_transform(airbnb_model):
    model,X=airbnb_model

    transformed=model.named_steps['prepare'].transform(X)

    assert transformed.shape[0]==len(X)
    assert np.isfinite(transformed).all()


def test_pipeline_predict(airbnb_model):
    model,X=airbnb_model

    predictions=model.predict(X)

    assert predictions.shape==(len(X),)
    assert np.isfinite(predictions).all()


def test_pickle_roundtrip(airbnb_model, tmp_path):
    model, X = airbnb_model

    path = tmp_path / 'model.pkl'

    with path.open('wb') as file:
        pickle.dump(model, file)

    with path.open('rb') as file:
        restored = pickle.load(file)

    np.testing.assert_allclose(
        restored.predict(X),
        model.predict(X))

