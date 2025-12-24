import agg_features
import numpy as np
import pandas as pd
import time_features
from collections import OrderedDict
from datetime import time, timedelta
from geodistance import build_countries_distance_matrix
from sklearn import preprocessing
from sys import maxint


TIME_WINDOWS = OrderedDict([("6h", timedelta(hours=6)), ("1d", timedelta(days=1)),
                            ("2d", timedelta(days=2)), ("7d", timedelta(days=7)),
                            ("15d", timedelta(days=15)), ("30d", timedelta(days=30))])


def wrangle_plasticcardfraud():
    """Carga el dataset de transacciones bancarias en crudo
    """
    raw_data = pd.read_csv("data/raw_plasticcardfraud.csv", delimiter=",")

    raw_data.loc[:,"datetime"] = pd.to_datetime(raw_data["datetime"], format="%Y-%m-%d %H:%M:%S")

    data = raw_data.sort_values(by="datetime")

    data = add_is_freq_entry_mode_feature(data)
    for time_window in TIME_WINDOWS.keys():
        data = add_trx_sum_feature(data, time_window)
        data = add_trx_count_feature(data, time_window)
        if time_window not in ("6h", "1d", "2d"):
            data = add_trx_time_confidence_feature(data, time_window)
    data = add_diff_trx_country_feature(data)
    countries_distance_matrix = build_countries_distance_matrix(data)
    data = add_inter_trx_speed_feature(data, countries_distance_matrix)

    with open("data/plasticcardfraud_debugging.csv", "w") as plasticcardfraud_file:
        data.to_csv(plasticcardfraud_file, index=False)

    data = data.drop(["id_merchant", "datetime", "country_code", "tokenized_pan", "id_mcc"], 1)

    # initialize label encoder
    le = preprocessing.LabelEncoder()

    # convert some features to numeric
    data.loc[:,"amount_group"] = le.fit_transform(data.loc[:,"amount_group"])
    data.loc[:,"mcc_group"] = le.fit_transform(data.loc[:,"mcc_group"])
    data.loc[:,"type"] = le.fit_transform(data.loc[:,"type"])

    with open("data/plasticcardfraud.csv", "w") as plasticcardfraud_file:
        data.to_csv(plasticcardfraud_file, index=False)
    return


def add_trx_sum_feature(data, time_window):
    feature_name = "trx_sum_" + time_window
    data.loc[:, feature_name] = pd.Series([-1 for x in range(len(data.index))], index=data.index)

    processed_trx = 0
    dataset_size = len(data)
    for client_pan in data.tokenized_pan.unique():
        client_trxs = data.loc[data.tokenized_pan == client_pan]

        for index, current_trx in client_trxs.iterrows():
            mask = (client_trxs.datetime > current_trx.datetime - TIME_WINDOWS[time_window]) & (client_trxs.datetime <= current_trx.datetime) & (client_trxs.index != index) & (client_trxs.is_fraud == 0)
            associated_trxs = client_trxs.loc[mask]

            data.set_value(index, feature_name, np.sum(associated_trxs.loc[:, "amount"]))

            processed_trx += 1
            print "{}/{} completado ({})".format(processed_trx, dataset_size, feature_name)

    return data


def add_trx_count_feature(data, time_window):
    feature_name = "trx_count_" + time_window
    data.loc[:, feature_name] = pd.Series([-1 for x in range(len(data.index))], index=data.index)

    processed_trx = 0
    dataset_size = len(data)
    for client_pan in data.tokenized_pan.unique():
        client_trxs = data.loc[data.tokenized_pan == client_pan]

        for index, current_trx in client_trxs.iterrows():
            mask = (client_trxs.datetime > current_trx.datetime - TIME_WINDOWS[time_window]) & (client_trxs.datetime <= current_trx.datetime) & (client_trxs.index != index) & (client_trxs.is_fraud == 0)
            associated_trxs = client_trxs.loc[mask]

            data.set_value(index, feature_name, len(associated_trxs))

            processed_trx += 1
            print "{}/{} completado ({})".format(processed_trx, dataset_size, feature_name)

    return data


def add_trx_time_confidence_feature(data, time_window):
    feature_name = "trx_time_confidence_" + time_window
    data.loc[:, feature_name] = pd.Series([0 for x in range(len(data.index))], index=data.index)

    processed_trx = 0
    dataset_size = len(data)
    for client_pan in data.tokenized_pan.unique():
        client_trxs = data.loc[data.tokenized_pan == client_pan]

        if len(client_trxs) > 1:
            for index, current_trx in client_trxs.iterrows():
                mask = (client_trxs.datetime > current_trx.datetime - TIME_WINDOWS[time_window]) & (client_trxs.datetime <= current_trx.datetime) & (client_trxs.index != index) & (client_trxs.is_fraud == 0)
                associated_trxs = client_trxs.loc[mask]

                if len(associated_trxs) > 0:
                    lower_limit, upper_limit = time_features.confidence_interval(associated_trxs.datetime)
                    current_trx_datetime = time(current_trx.datetime.hour, current_trx.datetime.minute)
                    if lower_limit <= current_trx_datetime <= upper_limit:
                        data.set_value(index, feature_name, 1)

                processed_trx += 1
                print "{}/{} completado ({})".format(processed_trx, dataset_size, feature_name)
        else:
            processed_trx += 1
            print "{}/{} completado ({})".format(processed_trx, dataset_size, feature_name)

    return data


def add_diff_trx_country_feature(data):
    feature_name = "diff_trx_country"
    data.loc[:, feature_name] = pd.Series([0 for x in range(len(data.index))], index=data.index)

    processed_trx = 0
    dataset_size = len(data)
    for client_pan in data.tokenized_pan.unique():
        client_trxs = data.loc[data.tokenized_pan == client_pan]

        if len(client_trxs) > 1:
            for index, current_trx in client_trxs.iterrows():
                mask = (client_trxs.datetime <= current_trx.datetime) & (client_trxs.index != index) & (client_trxs.is_fraud == 0)
                associated_trxs = client_trxs.loc[mask]

                if len(associated_trxs) > 0:
                    prev_trx_country = associated_trxs["country_code"].iloc[-1]
                    current_trx_country = current_trx.country_code
                    if current_trx_country is not prev_trx_country:
                        data.set_value(index, feature_name, 1)

                processed_trx += 1
                print "{}/{} completado ({})".format(processed_trx, dataset_size, feature_name)
        else:
            processed_trx += 1
            print "{}/{} completado ({})".format(processed_trx, dataset_size, feature_name)

    return data


def add_inter_trx_speed_feature(data, countries_distance_matrix):
    feature_name = "inter_trx_speed"
    data.loc[:, feature_name] = pd.Series([float(0.0) for x in range(len(data.index))], index=data.index)

    processed_trx = 0
    dataset_size = len(data)
    for client_pan in data.tokenized_pan.unique():
        client_trxs = data.loc[data.tokenized_pan == client_pan]

        if len(client_trxs) > 1:
            for index, current_trx in client_trxs.iterrows():
                mask = (client_trxs.datetime <= current_trx.datetime) & (client_trxs.index != index) & (client_trxs.is_fraud == 0)
                associated_trxs = client_trxs.loc[mask]

                if len(associated_trxs) > 0:
                    prev_trx_country = int(np.asscalar(associated_trxs["country_code"].iloc[-1]))
                    current_trx_country = int(current_trx.country_code)
                    if (not current_trx_country == prev_trx_country):
                        kilometers_distance = countries_distance_matrix.loc[current_trx_country, prev_trx_country]

                        prev_trx_datetime = associated_trxs["datetime"].iloc[-1]
                        time_delta = current_trx.datetime - prev_trx_datetime
                        hours_delta = (time_delta.days * 24 * 60 * 60 + time_delta.seconds) / float(60 * 60)

                        if hours_delta == 0:
                            inter_trx_speed = maxint
                        else:
                            inter_trx_speed = float(kilometers_distance / hours_delta)

                        data.set_value(index, feature_name, inter_trx_speed)

                processed_trx += 1
                print "{}/{} completado ({})".format(processed_trx, dataset_size, feature_name)
        else:
            processed_trx += 1
            print "{}/{} completado ({})".format(processed_trx, dataset_size, feature_name)

    return data


def add_is_freq_entry_mode_feature(data):
    feature_name = "is_freq_entry_mode"
    data.loc[:, feature_name] = pd.Series([0 for x in range(len(data.index))], index=data.index)

    processed_trx = 0
    dataset_size = len(data)
    for client_pan in data.tokenized_pan.unique():
        client_trxs = data.loc[data.tokenized_pan == client_pan]

        if len(client_trxs) > 1:
            for index, current_trx in client_trxs.iterrows():
                mask = (client_trxs.datetime <= current_trx.datetime) & (client_trxs.index != index) & (client_trxs.is_fraud == 0)
                associated_trxs = client_trxs.loc[mask]

                if len(associated_trxs > 0):
                    entry_mode_counts = np.bincount(associated_trxs["pos_entry_mode"].values)
                    most_freq_entry_mode = np.argmax(entry_mode_counts)
                    if current_trx.pos_entry_mode is most_freq_entry_mode:
                        data.set_value(index, feature_name, 1)

                processed_trx += 1
                print "{}/{} completado ({})".format(processed_trx, dataset_size, feature_name)
        else:
            processed_trx += 1
            print "{}/{} completado ({})".format(processed_trx, dataset_size, feature_name)

    return data
