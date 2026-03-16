"""
Test suite for the custom KNN classifier.

Tests cover:
- Basic classification accuracy on the Iris dataset
- Uniform vs distance weighting behavior
- Edge cases (k=1 should perfectly fit training data)
- Input validation
"""
import pytest
import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from knn import KNN


@pytest.fixture
def iris_data():
    """Load and split the Iris dataset for testing."""
    iris = datasets.load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test


@pytest.fixture
def simple_data():
    """Create a simple 2D dataset for predictable behavior."""
    X_train = np.array([[0, 0], [1, 1], [2, 2], [10, 10], [11, 11], [12, 12]])
    y_train = np.array([0, 0, 0, 1, 1, 1])
    return X_train, y_train


class TestKNNUniformWeighting:
    """Tests for KNN with uniform (majority vote) weighting."""

    def test_iris_accuracy_above_threshold(self, iris_data):
        """KNN with k=5 should achieve > 90% accuracy on Iris."""
        X_train, X_test, y_train, y_test = iris_data
        knn = KNN(k=5, weights='uniform')
        knn.fit(X_train, y_train)
        predictions = knn.predict(X_test)
        accuracy = (predictions == y_test).mean()
        assert accuracy > 0.90, f"Accuracy {accuracy:.2%} is below 90% threshold"

    def test_prediction_shape(self, iris_data):
        """Predictions should have the same length as input."""
        X_train, X_test, y_train, _ = iris_data
        knn = KNN(k=3, weights='uniform')
        knn.fit(X_train, y_train)
        predictions = knn.predict(X_test)
        assert len(predictions) == len(X_test)

    def test_predictions_are_valid_labels(self, iris_data):
        """All predictions should be from the set of training labels."""
        X_train, X_test, y_train, _ = iris_data
        knn = KNN(k=3, weights='uniform')
        knn.fit(X_train, y_train)
        predictions = knn.predict(X_test)
        unique_preds = set(predictions)
        unique_train = set(y_train)
        assert unique_preds.issubset(unique_train)


class TestKNNDistanceWeighting:
    """Tests for KNN with inverse-distance weighting."""

    def test_iris_accuracy_above_threshold(self, iris_data):
        """Distance-weighted KNN should also achieve > 90% on Iris."""
        X_train, X_test, y_train, y_test = iris_data
        knn = KNN(k=5, weights='distance')
        knn.fit(X_train, y_train)
        predictions = knn.predict(X_test)
        accuracy = (predictions == y_test).mean()
        assert accuracy > 0.90, f"Accuracy {accuracy:.2%} is below 90% threshold"

    def test_k1_perfect_on_training(self, simple_data):
        """With k=1, the model should perfectly predict training data."""
        X_train, y_train = simple_data
        knn = KNN(k=1, weights='distance')
        knn.fit(X_train, y_train)
        predictions = knn.predict(X_train)
        assert np.array_equal(predictions, y_train)


class TestKNNEdgeCases:
    """Tests for edge cases and special scenarios."""

    def test_k1_nearest_neighbor(self, simple_data):
        """k=1 should return the label of the single nearest point."""
        X_train, y_train = simple_data
        knn = KNN(k=1, weights='uniform')
        knn.fit(X_train, y_train)
        # Point close to class 0 cluster
        pred = knn.predict(np.array([[0.1, 0.1]]))
        assert pred[0] == 0
        # Point close to class 1 cluster
        pred = knn.predict(np.array([[10.1, 10.1]]))
        assert pred[0] == 1

    def test_single_point_prediction(self, iris_data):
        """Model should handle predicting a single data point."""
        X_train, X_test, y_train, _ = iris_data
        knn = KNN(k=3, weights='uniform')
        knn.fit(X_train, y_train)
        prediction = knn.predict(X_test[:1])
        assert len(prediction) == 1

    def test_invalid_weights_raises_error(self, simple_data):
        """Invalid weight string should raise ValueError."""
        X_train, y_train = simple_data
        knn = KNN(k=3, weights='invalid')
        knn.fit(X_train, y_train)
        with pytest.raises(ValueError, match="weights must be either"):
            knn.predict(np.array([[5, 5]]))

    def test_different_k_values(self, iris_data):
        """Model should work with various K values."""
        X_train, X_test, y_train, y_test = iris_data
        for k in [1, 3, 5, 7, 11]:
            knn = KNN(k=k, weights='uniform')
            knn.fit(X_train, y_train)
            predictions = knn.predict(X_test)
            accuracy = (predictions == y_test).mean()
            assert accuracy > 0.80, f"K={k}: Accuracy {accuracy:.2%} too low"
