import numpy as np

def accuracy_score(y_true, y_pred):
    return 1 - (sum(abs(y_true - y_pred)) / len(y_true))