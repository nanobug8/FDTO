import dataset as datasets
import pandas as pd
from collections import OrderedDict
from data_wrangler import wrangle_plasticcardfraud
from os.path import isfile
from sklearn.ensemble import BaggingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split


if not isfile("data/plasticcardfraud.csv"):
    wrangle_plasticcardfraud()
dataset = datasets.load_plasticcardfraud_agg_period_geo()

X_train, X_test, y_train, y_test = train_test_split(dataset.data,
                                                    dataset.target,
                                                    test_size=0.33,
                                                    random_state=10)

target = pd.DataFrame(pd.Series(y_test).value_counts(), columns=('Frequency',))
target['Percentage'] = (target['Frequency'] / target['Frequency'].sum()) * 100
target.index = ['Negative (Legitimate Trx)', 'Positive (Fraud Trx)']
target.loc['Total Trx'] = [y_test.shape[0], 1.]
print(target)

classifiers = {"DT": {"f": DecisionTreeClassifier()},
               "RF": {"f": RandomForestClassifier(n_estimators=500,
                                                  n_jobs=-1,
                                                  verbose=2)},
               "RP": {"f": BaggingClassifier(KNeighborsClassifier(),
                                             max_samples=0.5,
                                             max_features=0.5,
                                             n_jobs=-1,
                                             verbose=2)}}

# Fit the classifiers using the training dataset and predict from test data
for model in classifiers.keys():
    classifiers[model]["f"].fit(X_train, y_train)
    classifiers[model]["c"] = classifiers[model]["f"].predict(X_test)

measures = OrderedDict([("Accuracy", accuracy_score),
                        ("Precision", precision_score), ("Recall", recall_score),
                        ("F1Score", f1_score)])

results = pd.DataFrame(columns=measures.keys())

for model in classifiers.keys():
    results.loc[model] = [measures[measure](y_test, classifiers[model]["c"]) for measure in measures.keys()]

print results
