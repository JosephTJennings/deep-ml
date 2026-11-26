import math
import numpy as np

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    # sigmoid = (1 / (1+e**-x))

    # neuron = sigmoid((weight * feature) + bias)
    probabilities = np.matmul(features, weights) + bias
    mse = 0
    for i in range(len(probabilities)):
        probabilities[i] = 1 / (1 + np.exp(-probabilities[i]))
        mse += (labels[i] - probabilities[i]) ** 2
    mse = mse / len(probabilities)
    return np.round(probabilities, decimals=4), np.round(mse, decimals=4)