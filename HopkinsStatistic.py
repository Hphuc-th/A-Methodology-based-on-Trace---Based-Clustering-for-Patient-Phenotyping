from pandas import DataFrame
from numpy import random, amin, amax
from sklearn.neighbors import NearestNeighbors

def hopkins_statistic(pandas_dataframe, first_random_seed=1, second_random_seed=100):
    if type(pandas_dataframe) is not DataFrame:
        raise TypeError("Parameter 'pandas_dataframe' must be a pandas DataFrame.")
    if len(pandas_dataframe) < 3:
        raise ValueError("Parameter 'pandas_dataframe' must have 3 rows or more.")
    nearest_neighbor = NearestNeighbors()
    nearest_neighbor.fit(pandas_dataframe)
    n = len(pandas_dataframe)
    m = max(int(n * 0.1), 1)
    nColumns = len(pandas_dataframe.columns)
    sum_u_distances = 0
    random.seed(first_random_seed)
    for _ in range(m):
        random_row = random.uniform(amin(pandas_dataframe, axis=0), amax(pandas_dataframe, axis=0), nColumns).tolist()
        u_distance, _ = nearest_neighbor.kneighbors([random_row], n_neighbors=1, return_distance=True)
        sum_u_distances = sum_u_distances + u_distance[0][0]
    second_random_sample = pandas_dataframe.sample(m, random_state=second_random_seed)
    w_distances, _ = nearest_neighbor.kneighbors(second_random_sample, n_neighbors=2, return_distance=True)
    sum_w_distances = 0
    for i in range(len(w_distances)):
        sum_w_distances = sum_w_distances + w_distances[i][1]
    if (sum_u_distances + sum_w_distances) == 0:
        raise ValueError("Division by zero (sum_u_distances + sum_w_distances is 0).")
    return sum_u_distances / (sum_u_distances + sum_w_distances)
