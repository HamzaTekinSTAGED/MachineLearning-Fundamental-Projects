# Check IrisDataset folder to see How I used it

import numpy as np

class LinearRegression:
    def __init__(self, learning_rate=0.01, epochs=1000):
        # fundamental parameters for linear regression
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None

    
    def fit(self, X, y):
        # initialize weights and bias as O
        self.weights = np.zeros(X.shape[1])
        self.bias=0;
        # number of entryies
        m = X.shape[0]
        
        # linear regression algorithm
        for epoch in range(self.epochs):
            prediction = np.dot(X, self.weights) + self.bias
            Jw = 1/m * np.sum((prediction - y)**2)

            # compute gradients
            gradient_w = 2/m * np.dot(prediction - y, X)
            gradient_b = 2/m * np.sum(prediction - y)
            
            # update weights and bias according to gradients and learning rate.
            self.weights -= self.lr * gradient_w
            self.bias -= self.lr * gradient_b

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias
    
    def r2score(self, X, y):
        avg_Y = np.mean(y)
        prd_Y = self.predict(X)
        SSR = np.sum((y - prd_Y)**2)
        SST = np.sum((y - avg_Y)**2)
        r2 = 1 - (SSR / SST)
        return r2
        