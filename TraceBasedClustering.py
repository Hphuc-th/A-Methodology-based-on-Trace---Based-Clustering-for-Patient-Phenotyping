from pandas import DataFrame, Series
from sklearn.cluster import KMeans
from seaborn import heatmap
import matplotlib.pyplot as plt

class TraceBasedClustering:
    def __init__(self, k, clustering_algorithm, match_function, random_seed=1):
        available_values_for_clustering_algorithm = ['kmeans']
        available_values_for_match_function = ['jaccard2', 'dice']
        if type(k) is not int:
            raise TypeError("Parameter 'k' must be an integer.")
        if clustering_algorithm not in available_values_for_clustering_algorithm:
            raise ValueError("Invalid clustering algorithm.")
        if match_function not in available_values_for_match_function:
            raise ValueError("Invalid match function.")
        if type(random_seed) is not int:
            raise TypeError("Parameter 'random_seed' must be an integer.")
        self.k = k
        self.clusteringAlgorithm = clustering_algorithm
        self.matchFunction = match_function
        self.randomSeed = random_seed

    def generateSetOfPartitions(self, pandas_dataframe):
        if type(pandas_dataframe) is not DataFrame:
            raise TypeError("Parameter 'pandas_dataframe' must be a pandas DataFrame.")
        dictionary_of_partitions = {}
        if self.clusteringAlgorithm == 'kmeans':
            current_random_seed = self.randomSeed
            for number_of_clusters in range(2, self.k+1):
                kmeans_alg = KMeans(n_clusters=number_of_clusters, random_state=current_random_seed).fit(pandas_dataframe)
                list_of_clusters = []
                for cluster in range(number_of_clusters):
                    sub_dataframe = pandas_dataframe[kmeans_alg.labels_ == cluster]
                    list_of_clusters.append(sub_dataframe.index.tolist())
                current_random_seed += 3
                dictionary_of_partitions[number_of_clusters] = list_of_clusters
        else:
            raise ValueError("Invalid clustering algorithm.")
        return dictionary_of_partitions

    def generateMatrixOfMatches(self, set_of_partitions, save_to_file=None):
        if type(set_of_partitions) is not dict:
            raise TypeError("Parameter 'set_of_partitions' must be a dictionary.")
        matrix_of_matches = DataFrame()
        number_of_clusters_of_partition_k = self.k
        for cluster_of_partition_k in range(number_of_clusters_of_partition_k):
            cluster_of_partition_k_as_set = set(set_of_partitions[self.k][cluster_of_partition_k])
            temporal_list = []
            for current_partition in range(2, self.k):
                max_value_of_match = -1
                cluster_with_max_value_of_match = None
                for current_cluster in range(current_partition):
                    cluster_of_current_partition_as_set = set(set_of_partitions[current_partition][current_cluster])
                    if self.matchFunction == 'jaccard2':
                        intersection = cluster_of_partition_k_as_set.intersection(cluster_of_current_partition_as_set)
                        value_of_match = len(intersection) / len(cluster_of_current_partition_as_set)
                        if value_of_match > max_value_of_match:
                            max_value_of_match = value_of_match
                            cluster_with_max_value_of_match = current_cluster
                    elif self.matchFunction == 'dice':
                        intersection = cluster_of_partition_k_as_set.intersection(cluster_of_current_partition_as_set)
                        value_of_match = (2 * len(intersection)) / (
                                len(cluster_of_partition_k_as_set) + len(cluster_of_current_partition_as_set))
                        if value_of_match > max_value_of_match:
                            max_value_of_match = value_of_match
                            cluster_with_max_value_of_match = current_cluster
                    else:
                        raise ValueError("Invalid match function.")
                temporal_list.append((max_value_of_match, 'cluster' + str(cluster_with_max_value_of_match)))
            matrix_of_matches['partition' + str(self.k) + '_cluster' + str(cluster_of_partition_k)] = Series(temporal_list)
        matrix_of_matches.rename(index=lambda x: 'partition' + str(x + 2), inplace=True)
        if save_to_file:
            matrix_of_matches.to_csv(save_to_file, index_label="row_name")
        return matrix_of_matches

    def visualizeMatrixOfMatches(self, matrix_of_matches, figsize=None, save_to_file=None):
        if type(matrix_of_matches) is not DataFrame:
            raise TypeError("Parameter 'matrix_of_matches' must be a pandas DataFrame.")
        matrix = matrix_of_matches.applymap(lambda value: value[0])
        matrix.index = ['p' + str(i) for i in range(2, self.k)]
        matrix.columns = ['p' + str(self.k) + '_c' + str(i) for i in range(self.k)]
        plt.clf()
        if figsize:
            plt.figure(figsize=figsize)
        heat_map_axes = heatmap(matrix, cbar_kws=dict(use_gridspec=False, location="left"))
        heat_map_axes.xaxis.tick_top()
        heat_map_axes.yaxis.tick_right()
        for tick in heat_map_axes.get_xticklabels():
            tick.set_rotation(90)
        if save_to_file:
            heat_map_axes.get_figure().savefig(save_to_file)
        return heat_map_axes

    def selectClustersByMeanMedian(self, matrix_of_matches, mean_greater_or_equal_than, median_greater_or_equal_than, criterion='mean_and_median'):
        available_values_for_criterion = ['mean_and_median', 'mean_or_median', 'only_mean', 'only_median', 'no_measure']
        if type(matrix_of_matches) is not DataFrame:
            raise TypeError("Parameter 'matrix_of_matches' must be a pandas DataFrame.")
        final_list = []
        matrix = matrix_of_matches.applymap(lambda value: value[0])
        for column in matrix.columns:
            current_column = matrix.loc[:, column]
            current_column_mean = current_column.mean()
            current_column_median = current_column.median()
            if criterion == 'mean_and_median' and current_column_mean >= mean_greater_or_equal_than and current_column_median >= median_greater_or_equal_than:
                final_list.append((column, "mean=" + str(current_column_mean), "median=" + str(current_column_median)))
            elif criterion == 'mean_or_median' and (current_column_mean >= mean_greater_or_equal_than or current_column_median >= median_greater_or_equal_than):
                final_list.append((column, "mean=" + str(current_column_mean), "median=" + str(current_column_median)))
            elif criterion == 'only_mean' and current_column_mean >= mean_greater_or_equal_than:
                final_list.append((column, "mean=" + str(current_column_mean), "median=" + str(current_column_median)))
            elif criterion == 'only_median' and current_column_median >= median_greater_or_equal_than:
                final_list.append((column, "mean=" + str(current_column_mean), "median=" + str(current_column_median)))
            elif criterion == 'no_measure':
                final_list.append((column, "mean=" + str(current_column_mean), "median=" + str(current_column_median)))
        return final_list
