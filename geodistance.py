import numpy as np
import pandas as pd
from geopy.distance import great_circle


def build_countries_distance_matrix(data):
    countries = pd.read_csv("data/countries.csv", delimiter=",")
    countries = countries.drop(["country_name", "capital_name"], 1)

    country_codes = data.country_code.unique()
    num_countries = len(country_codes)

    matrix = np.zeros((num_countries, num_countries))
    countries_distance_matrix = pd.DataFrame(matrix, index=country_codes, columns=country_codes)
    for orig_country_code in country_codes:
        for dst_country_code in country_codes:
            if dst_country_code is not orig_country_code:
                orig_country = countries.loc[countries.country_code == orig_country_code]
                dst_country = countries.loc[countries.country_code == dst_country_code]

                orig_country_coords = (orig_country.latitude.values[0], orig_country.longitude.values[0])
                dst_country_coords = (dst_country.latitude.values[0], dst_country.longitude.values[0])

                distance = great_circle(orig_country_coords, dst_country_coords).kilometers
                countries_distance_matrix.loc[orig_country_code, dst_country_code] = distance
                countries_distance_matrix.loc[dst_country_code, orig_country_code] = distance

    return countries_distance_matrix
