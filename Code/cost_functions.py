import numpy as np
import math
import copy

class GaussianCostFunction:
    """
    Implements a cost function for fitting a Gaussian (normal) distribution.
    """
    def __init__(self, features, y_true):
        """
        The constructor takes the feature matrix and true y values
        for the training data.
        """
        self.training_features = features
        self.y_true = y_true
        
    
    def predict(self, features, params):
        """
        Predicts the y values for each data point
        using the feature matrix and the model parameters.
        
        We expect that the features are a Nx1 matrix of
        x values.  The params is a length-2 array of the
        mean (mu) and std deviation (sigma).
        """
        def gaussian_single_var(x, mu, sigma):
            top = math.e**(-0.5*((x-mu)/sigma)**2)
            bottom = sigma*math.sqrt(2*math.pi)
            return top/bottom
        vectorized_gaussian_single_var = np.vectorize(gaussian_single_var)
        def gaussian_model(x,mu,sigma):
            x_dupe = copy.deepcopy(x)
            return vectorized_gaussian_single_var(x_dupe,mu,sigma)
        return gaussian_model(features, params[0], params[1])

    
        
    def _mse(self, y_true, pred_y):
        """
        Calculates the mean-squared error between the predicted and
        true y values.
        """
        return np.mean((np.subtract(y_true, pred_y))**2)
        
        
    def cost(self, params):
        """
        Calculates the cost function value for the model's predictions
        using the given params.
        
        This should:
        1. Use the params and data's features to predict the y values
        2. Calculate the error between the true and predicted y values
        3. Return the error
        """
        y_pred = self.predict(self.training_features, params)
        return self._mse(self.y_true, y_pred)
        
class LinearCostFunction:
    """
    Implements a cost function for a linear regression model.
    """
    def __init__(self, features, y_true):
        """
        The constructor takes the feature matrix and true y values
        for the training data.
        
        """
        self.training_features = features
        self.y_true = y_true
    
    def predict(self, features, params):
        """
        Predicts the y values for each data point
        using the feature matrix and the model parameters.
        
        We expect that the features are a NxM matrix.
        The params are a 1D array of length M.
        """

        # def multiple_linear_regression(x, w):
        #     # the predictor values will be put vertically in the columns of x
        #     x = np.c_[x, np.ones(len(x))]
        #     # print(x)
        return features @ np.transpose(params)
        
    def _mse(self, y_true, pred_y):
        """
        Calculates the mean-squared error between the predicted and
        true y values.
        """
        return np.mean((np.subtract(y_true, pred_y)) ** 2)
        
        
    def cost(self, params):
        """
        Calculates the cost function value for the model's predictions
        using the given params.
        
        This should:
        1. Use the params and data's features to predict the y values
        2. Calculate the error between the true and predicted y values
        3. Return the error
        """
        y_pred = self.predict(self.training_features, params)
        return self._mse(self.y_true, y_pred)