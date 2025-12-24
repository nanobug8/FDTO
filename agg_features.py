from math import sqrt
import numpy as np


def confidence_interval(input_vector):
    std_dev = np.std(input_vector)
    mean = np.mean(input_vector)
    aux = 1.65 * std_dev / sqrt(len(input_vector))

    lower_limit = mean - aux
    upper_limit = mean + aux

    return lower_limit, upper_limit
