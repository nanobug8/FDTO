import vonmises
from datetime import time
from math import pi, sqrt


def mean(time_array):
    minutes_array = [t.hour*60 + t.minute for t in time_array]
    vm_minutes_array = [(minutes*(2*pi/1440))- pi for minutes in minutes_array]
    mean_vm_minutes = vonmises.mean(vm_minutes_array)
    mean_minutes = int((mean_vm_minutes+pi)/(2*pi/1440))
    mean_time = time(mean_minutes/60, mean_minutes%60)

    return mean_time


def confidence_interval(time_array):
    minutes_array = [t.hour*60 + t.minute for t in time_array]
    vm_minutes_array = [(minutes*(2*pi/1440))-pi for minutes in minutes_array]
    std_dev_vm_minutes = vonmises.std_dev(vm_minutes_array)
    mean_vm_minutes = vonmises.mean(vm_minutes_array) + pi
    aux = 1.65 * std_dev_vm_minutes / sqrt(len(time_array))

    low = ((mean_vm_minutes - aux) % (2*pi))
    low_minutes = int(low/(2*pi/1440))
    low_time = time(low_minutes/60, low_minutes%60)

    high = ((mean_vm_minutes + aux) % (2*pi))
    high_minutes = int(high/(2*pi/1440))
    high_time = time(high_minutes/60, high_minutes%60)

    return low_time, high_time
