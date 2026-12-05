
import numpy as np

def rmse(y_true, y_pred):
    # Write your code here
    if y_true.size == 0 or y_pred.size == 0 or y_true.shape != y_pred.shape:
        raise ValueError

    return round(np.sqrt(np.mean((y_pred - y_true) ** 2)), 3)