import numpy as np
import pandas as pd


class Bunch(dict):
    """Estructura de datos para datasets.
    Objeto de tipo diccionario que expone sus claves (keys) como atributos."""
    def __init__(self, **kwargs):
        dict.__init__(self, kwargs)
        self.__dict__ = self


def load_plasticcardfraud():
    """Carga y devuelve el dataset de transacciones bancarias de tarjetas de
    credito/debito etiquetadas en fraude/no fraude, incluyendo atributos
    agregados en el preprocesamiento del dataset.
    Returns
    -------
    data : Bunch
        Objeto de tipo diccionario, sus atributos mas relevantes son:
        'data', los datos de aprendizaje, 'feature_names', el nombre de cada
        atributo de aprendizaje, 'target', la etiqueta de clasificacion,
        'target_name', el significado de la etiqueta, y 'name', el nombre del
        dataset.
    """
    raw_data = pd.read_csv("data/plasticcardfraud.csv", delimiter=",")

    target = raw_data["is_fraud"].values.astype(np.int)

    data = raw_data.drop(["is_fraud"], 1)

    return Bunch(data=data.values, feature_names=data.columns.values,
                 target=target, target_name=["not fraud", "fraud"],
                 name="PlasticCardFraud")


def load_plasticcardfraud_raw():
    """Carga y devuelve el dataset de transacciones bancarias de tarjetas de
    credito/debito etiquetadas en fraude/no fraude, sin incluir los atributos
    agregados en el preprocesamiento del dataset.
    Returns
    -------
    data : Bunch
        Objeto de tipo diccionario, sus atributos mas relevantes son:
        'data', los datos de aprendizaje, 'feature_names', el nombre de cada
        atributo de aprendizaje, 'target', la etiqueta de clasificacion,
        'target_name', el significado de la etiqueta, y 'name', el nombre del
        dataset.
    """
    raw_data = pd.read_csv("data/plasticcardfraud.csv", delimiter=",")

    target = raw_data["is_fraud"].values.astype(np.int)

    data = raw_data.drop(["is_fraud"], 1)
    data = data.drop(["is_freq_entry_mode"], 1)
    data = data.drop(["trx_sum_6h"], 1)
    data = data.drop(["trx_sum_1d"], 1)
    data = data.drop(["trx_sum_2d"], 1)
    data = data.drop(["trx_sum_7d"], 1)
    data = data.drop(["trx_sum_15d"], 1)
    data = data.drop(["trx_sum_30d"], 1)
    data = data.drop(["trx_count_6h"], 1)
    data = data.drop(["trx_count_1d"], 1)
    data = data.drop(["trx_count_2d"], 1)
    data = data.drop(["trx_count_7d"], 1)
    data = data.drop(["trx_count_15d"], 1)
    data = data.drop(["trx_count_30d"], 1)
    data = data.drop(["trx_time_confidence_7d"], 1)
    data = data.drop(["trx_time_confidence_15d"], 1)
    data = data.drop(["trx_time_confidence_30d"], 1)
    data = data.drop(["non_business_day"], 1)
    data = data.drop(["diff_trx_country"], 1)
    data = data.drop(["inter_trx_speed"], 1)

    return Bunch(data=data.values, feature_names=data.columns.values,
                 target=target, target_name=["not fraud", "fraud"],
                 name="PlasticCardFraud")


def load_plasticcardfraud_agg():
    """Carga y devuelve el dataset de transacciones bancarias de tarjetas de
    credito/debito etiquetadas en fraude/no fraude, sin incluir los atributos
    agregados en el preprocesamiento del dataset.
    Returns
    -------
    data : Bunch
        Objeto de tipo diccionario, sus atributos mas relevantes son:
        'data', los datos de aprendizaje, 'feature_names', el nombre de cada
        atributo de aprendizaje, 'target', la etiqueta de clasificacion,
        'target_name', el significado de la etiqueta, y 'name', el nombre del
        dataset.
    """
    raw_data = pd.read_csv("data/plasticcardfraud.csv", delimiter=",")

    target = raw_data["is_fraud"].values.astype(np.int)

    data = raw_data.drop(["is_fraud"], 1)
    data = data.drop(["type"], 1)
    data = data.drop(["time_range"], 1)
    data = data.drop(["mcc_group"], 1)
    data = data.drop(["is_upscale"], 1)
    data = data.drop(["is_citi_trx"], 1)
    data = data.drop(["pos_entry_mode"], 1)
    data = data.drop(["amount_group"], 1)
    data = data.drop(["id_issuer"], 1)
    data = data.drop(["amount"], 1)
    data = data.drop(["trx_time_confidence_7d"], 1)
    data = data.drop(["trx_time_confidence_15d"], 1)
    data = data.drop(["trx_time_confidence_30d"], 1)
    data = data.drop(["non_business_day"], 1)
    data = data.drop(["diff_trx_country"], 1)
    data = data.drop(["inter_trx_speed"], 1)

    return Bunch(data=data.values, feature_names=data.columns.values,
                 target=target, target_name=["not fraud", "fraud"],
                 name="PlasticCardFraud")


def load_plasticcardfraud_raw_agg():
    """Carga y devuelve el dataset de transacciones bancarias de tarjetas de
    credito/debito etiquetadas en fraude/no fraude, sin incluir los atributos
    agregados en el preprocesamiento del dataset.
    Returns
    -------
    data : Bunch
        Objeto de tipo diccionario, sus atributos mas relevantes son:
        'data', los datos de aprendizaje, 'feature_names', el nombre de cada
        atributo de aprendizaje, 'target', la etiqueta de clasificacion,
        'target_name', el significado de la etiqueta, y 'name', el nombre del
        dataset.
    """
    raw_data = pd.read_csv("data/plasticcardfraud.csv", delimiter=",")

    target = raw_data["is_fraud"].values.astype(np.int)

    data = raw_data.drop(["is_fraud"], 1)
    data = data.drop(["trx_time_confidence_7d"], 1)
    data = data.drop(["trx_time_confidence_15d"], 1)
    data = data.drop(["trx_time_confidence_30d"], 1)
    data = data.drop(["non_business_day"], 1)
    data = data.drop(["diff_trx_country"], 1)
    data = data.drop(["inter_trx_speed"], 1)

    return Bunch(data=data.values, feature_names=data.columns.values,
                 target=target, target_name=["not fraud", "fraud"],
                 name="PlasticCardFraud")


def load_plasticcardfraud_raw_period():
    """Carga y devuelve el dataset de transacciones bancarias de tarjetas de
    credito/debito etiquetadas en fraude/no fraude, sin incluir los atributos
    agregados en el preprocesamiento del dataset.
    Returns
    -------
    data : Bunch
        Objeto de tipo diccionario, sus atributos mas relevantes son:
        'data', los datos de aprendizaje, 'feature_names', el nombre de cada
        atributo de aprendizaje, 'target', la etiqueta de clasificacion,
        'target_name', el significado de la etiqueta, y 'name', el nombre del
        dataset.
    """
    raw_data = pd.read_csv("data/plasticcardfraud.csv", delimiter=",")

    target = raw_data["is_fraud"].values.astype(np.int)

    data = raw_data.drop(["is_fraud"], 1)
    data = data.drop(["is_freq_entry_mode"], 1)
    data = data.drop(["trx_sum_6h"], 1)
    data = data.drop(["trx_sum_1d"], 1)
    data = data.drop(["trx_sum_2d"], 1)
    data = data.drop(["trx_sum_7d"], 1)
    data = data.drop(["trx_sum_15d"], 1)
    data = data.drop(["trx_sum_30d"], 1)
    data = data.drop(["trx_count_6h"], 1)
    data = data.drop(["trx_count_1d"], 1)
    data = data.drop(["trx_count_2d"], 1)
    data = data.drop(["trx_count_7d"], 1)
    data = data.drop(["trx_count_15d"], 1)
    data = data.drop(["trx_count_30d"], 1)
    data = data.drop(["non_business_day"], 1)
    data = data.drop(["diff_trx_country"], 1)
    data = data.drop(["inter_trx_speed"], 1)

    return Bunch(data=data.values, feature_names=data.columns.values,
                 target=target, target_name=["not fraud", "fraud"],
                 name="PlasticCardFraud")


def load_plasticcardfraud_raw_agg_period():
    """Carga y devuelve el dataset de transacciones bancarias de tarjetas de
    credito/debito etiquetadas en fraude/no fraude, sin incluir los atributos
    agregados en el preprocesamiento del dataset.
    Returns
    -------
    data : Bunch
        Objeto de tipo diccionario, sus atributos mas relevantes son:
        'data', los datos de aprendizaje, 'feature_names', el nombre de cada
        atributo de aprendizaje, 'target', la etiqueta de clasificacion,
        'target_name', el significado de la etiqueta, y 'name', el nombre del
        dataset.
    """
    raw_data = pd.read_csv("data/plasticcardfraud.csv", delimiter=",")

    target = raw_data["is_fraud"].values.astype(np.int)

    data = raw_data.drop(["is_fraud"], 1)
    data = data.drop(["is_freq_entry_mode"], 1)
    data = data.drop(["trx_sum_6h"], 1)
    data = data.drop(["trx_sum_1d"], 1)
    data = data.drop(["trx_sum_2d"], 1)
    data = data.drop(["trx_sum_7d"], 1)
    data = data.drop(["trx_sum_15d"], 1)
    data = data.drop(["trx_sum_30d"], 1)
    data = data.drop(["trx_count_6h"], 1)
    data = data.drop(["trx_count_1d"], 1)
    data = data.drop(["trx_count_2d"], 1)
    data = data.drop(["trx_count_7d"], 1)
    data = data.drop(["trx_count_15d"], 1)
    data = data.drop(["trx_count_30d"], 1)
    data = data.drop(["trx_time_confidence_7d"], 1)
    data = data.drop(["trx_time_confidence_15d"], 1)
    data = data.drop(["trx_time_confidence_30d"], 1)

    return Bunch(data=data.values, feature_names=data.columns.values,
                 target=target, target_name=["not fraud", "fraud"],
                 name="PlasticCardFraud")


def load_plasticcardfraud_raw_geo():
    """Carga y devuelve el dataset de transacciones bancarias de tarjetas de
    credito/debito etiquetadas en fraude/no fraude, sin incluir los atributos
    agregados en el preprocesamiento del dataset.
    Returns
    -------
    data : Bunch
        Objeto de tipo diccionario, sus atributos mas relevantes son:
        'data', los datos de aprendizaje, 'feature_names', el nombre de cada
        atributo de aprendizaje, 'target', la etiqueta de clasificacion,
        'target_name', el significado de la etiqueta, y 'name', el nombre del
        dataset.
    """
    raw_data = pd.read_csv("data/plasticcardfraud.csv", delimiter=",")

    target = raw_data["is_fraud"].values.astype(np.int)

    data = raw_data.drop(["is_fraud"], 1)
    data = data.drop(["is_freq_entry_mode"], 1)
    data = data.drop(["trx_sum_6h"], 1)
    data = data.drop(["trx_sum_1d"], 1)
    data = data.drop(["trx_sum_2d"], 1)
    data = data.drop(["trx_sum_7d"], 1)
    data = data.drop(["trx_sum_15d"], 1)
    data = data.drop(["trx_sum_30d"], 1)
    data = data.drop(["trx_count_6h"], 1)
    data = data.drop(["trx_count_1d"], 1)
    data = data.drop(["trx_count_2d"], 1)
    data = data.drop(["trx_count_7d"], 1)
    data = data.drop(["trx_count_15d"], 1)
    data = data.drop(["trx_count_30d"], 1)
    data = data.drop(["non_business_day"], 1)

    return Bunch(data=data.values, feature_names=data.columns.values,
                 target=target, target_name=["not fraud", "fraud"],
                 name="PlasticCardFraud")


def load_plasticcardfraud_agg_period_geo():
    """Carga y devuelve el dataset de transacciones bancarias de tarjetas de
    credito/debito etiquetadas en fraude/no fraude, sin incluir los atributos
    agregados en el preprocesamiento del dataset.
    Returns
    -------
    data : Bunch
        Objeto de tipo diccionario, sus atributos mas relevantes son:
        'data', los datos de aprendizaje, 'feature_names', el nombre de cada
        atributo de aprendizaje, 'target', la etiqueta de clasificacion,
        'target_name', el significado de la etiqueta, y 'name', el nombre del
        dataset.
    """
    raw_data = pd.read_csv("data/plasticcardfraud.csv", delimiter=",")

    target = raw_data["is_fraud"].values.astype(np.int)

    data = raw_data.drop(["is_fraud"], 1)
    data = data.drop(["type"], 1)
    data = data.drop(["time_range"], 1)
    data = data.drop(["mcc_group"], 1)
    data = data.drop(["is_upscale"], 1)
    data = data.drop(["is_citi_trx"], 1)
    data = data.drop(["pos_entry_mode"], 1)
    data = data.drop(["amount_group"], 1)
    data = data.drop(["id_issuer"], 1)
    data = data.drop(["amount"], 1)
    data = data.drop(["non_business_day"], 1)

    return Bunch(data=data.values, feature_names=data.columns.values,
                 target=target, target_name=["not fraud", "fraud"],
                 name="PlasticCardFraud")


def load_plasticcardfraud_raw_nonb():
    """Carga y devuelve el dataset de transacciones bancarias de tarjetas de
    credito/debito etiquetadas en fraude/no fraude, sin incluir los atributos
    agregados en el preprocesamiento del dataset.
    Returns
    -------
    data : Bunch
        Objeto de tipo diccionario, sus atributos mas relevantes son:
        'data', los datos de aprendizaje, 'feature_names', el nombre de cada
        atributo de aprendizaje, 'target', la etiqueta de clasificacion,
        'target_name', el significado de la etiqueta, y 'name', el nombre del
        dataset.
    """
    raw_data = pd.read_csv("data/plasticcardfraud.csv", delimiter=",")

    target = raw_data["is_fraud"].values.astype(np.int)

    data = raw_data.drop(["is_fraud"], 1)
    data = data.drop(["is_freq_entry_mode"], 1)
    data = data.drop(["trx_sum_6h"], 1)
    data = data.drop(["trx_sum_1d"], 1)
    data = data.drop(["trx_sum_2d"], 1)
    data = data.drop(["trx_sum_7d"], 1)
    data = data.drop(["trx_sum_15d"], 1)
    data = data.drop(["trx_sum_30d"], 1)
    data = data.drop(["trx_count_6h"], 1)
    data = data.drop(["trx_count_1d"], 1)
    data = data.drop(["trx_count_2d"], 1)
    data = data.drop(["trx_count_7d"], 1)
    data = data.drop(["trx_count_15d"], 1)
    data = data.drop(["trx_count_30d"], 1)
    data = data.drop(["trx_time_confidence_7d"], 1)
    data = data.drop(["trx_time_confidence_15d"], 1)
    data = data.drop(["trx_time_confidence_30d"], 1)
    data = data.drop(["diff_trx_country"], 1)
    data = data.drop(["inter_trx_speed"], 1)

    return Bunch(data=data.values, feature_names=data.columns.values,
                 target=target, target_name=["not fraud", "fraud"],
                 name="PlasticCardFraud")
