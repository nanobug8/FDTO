from math import atan, cos, log, pi, sin, sqrt

def mean(data):
    sin_data = [sin(x) for x in data]
    cos_data = [cos(x) for x in data]

    sin_sum = sum(sin_data)
    cos_sum = sum(cos_data)

    denominator = sqrt(pow(cos_sum, 2) + pow(sin_sum, 2)) + cos_sum

    if denominator != 0:
        result = 2 * atan(sin_sum/denominator)
    else:
        result = -pi

    return result

def std_dev(data):
    sin_data = [sin(x) for x in data]
    cos_data = [cos(x) for x in data]

    sin_sum = sum(sin_data)
    cos_sum = sum(cos_data)

    denominator = pow(sin_sum/len(data), 2) + pow(cos_sum/len(data), 2)
    
    if denominator > 1:
        denominator = 1

    result = sqrt(log(1/denominator))
    
    return result
