import numpy as np
from collections import Counter

def euclidean_distance(point1, point2):
    """Calculate the Euclidean distance between two points."""
    return np.sqrt(np.sum((point1 - point2) ** 2))

class KNN:
    """
    K-Nearest Neighbors Classifier Implementation.
    
    Attributes:
        k (int): Number of neighbors to consider.
        weights (str): Weight function used in prediction. 'uniform' or 'distance'.
    """
    def __init__(self, k: int = 3, weights: str = 'uniform'):
        self.k = k
        self.weights = weights
        self.X_train = None
        self.y_train = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Store the training data.
        
        Args:
            X (np.ndarray): Training features.
            y (np.ndarray): Training labels.
        """
        self.X_train = np.array(X)
        self.y_train = np.array(y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict the class labels for the provided data.
        
        Args:
            X (np.ndarray): Features to predict.
            
        Returns:
            np.ndarray: Predicted labels.
        """
        X = np.array(X)
        predictions = [self._predict(x) for x in X]
        return np.array(predictions)

    def _predict(self, x: np.ndarray):
        """Predict the class label for a single data point."""
        # Compute distances between x and all examples in the training set
        distances = np.array([euclidean_distance(x, x_train) for x_train in self.X_train])
        
        # Sort by distance and return indices of the first k neighbors
        k_indices = np.argsort(distances)[:self.k]
        
        # Extract the labels and distances of the k nearest neighbors
        k_nearest_labels = self.y_train[k_indices]
        k_nearest_distances = distances[k_indices]
        
        if self.weights == 'uniform':
            # Majority vote
            counts = Counter(k_nearest_labels)
            return counts.most_common(1)[0][0]
        elif self.weights == 'distance':
            # Weighted vote based on inverse distance
            # Add a small epsilon to avoid division by zero
            weights = 1 / (k_nearest_distances + 1e-10)
            
            unique_labels = np.unique(k_nearest_labels)
            label_scores = {label: 0 for label in unique_labels}
            
            for label, weight in zip(k_nearest_labels, weights):
                label_scores[label] += weight
                
            return max(label_scores, key=label_scores.get)
        else:
            raise ValueError("weights must be either 'uniform' or 'distance'")