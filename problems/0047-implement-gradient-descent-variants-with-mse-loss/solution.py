import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """
    def sgd(X, y, weights, learning_rate, n_epochs, batch_size=1):
        for _ in range(n_epochs):
            for sample, truth in zip(X, y):
                pred = sample @ weights
                error = pred - truth
                grad = sample * error * 2
                weights = weights - (grad * learning_rate)
        return weights

    def bgd(X, y, weights, learning_rate, n_epochs, batch_size=1):
        for i in range(n_epochs):
            pred = X @ weights
            error = pred - y
            grad = X.T @ error / len(y) * 2
            weights = weights - (grad * learning_rate)
        return weights

    def mbgd(X, y, weights, learning_rate, n_epochs, batch_size=1):
        # same as full batch gradient_descent, find many grads in a batch
        # apply batch update

        # we batch X, reduce num rows keep cols the same 
        # this allows us to still do X[i...] @ weights
        for i in range(n_epochs):
            batchIdx = 0
            while batchIdx < X.shape[0]:
                end = min(batchIdx + batch_size, X.shape[0])
                curBatch = X[batchIdx : end]
                pred = curBatch @ weights
                error = pred - y[batchIdx : end]
                grad = curBatch.T @ error / len(error) * 2
                weights = weights - (grad * learning_rate)
                batchIdx = end
        return weights

    # method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    if method == 'batch':
        return bgd(X, y, weights, learning_rate, n_epochs, batch_size=1)
    elif method == 'stochastic':
        return sgd(X, y, weights, learning_rate, n_epochs, batch_size)
    elif method == "mini_batch":
        return mbgd(X, y, weights, learning_rate, n_epochs, batch_size)
    else:
        return []
