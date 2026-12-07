from pathlib import Path
import numpy as np
import pandas as pd
from numpy.linalg import norm
from tqdm import tqdm
from sklearn.decomposition import PCA
from .io import read_json
import csv
class create_network():
    def create_feature_network(self,feature_matrix):
        similarity_matrix = np.zeros([feature_matrix.shape[0],feature_matrix.shape[0]])
        for i in tqdm(range(feature_matrix.shape[0]),desc="Computing similarity"):
            for j in range(feature_matrix.shape[0]):
                row1 = np.array(feature_matrix.iloc[i])
                row2 = np.array(feature_matrix.iloc[j])
                score = np.dot(row1,row2)/(norm(row1)*norm(row2))
                similarity_matrix[i][j] = similarity_matrix[j][i] = score
        print("similarity matrix is created!")
        return similarity_matrix

def features_construct_graph1(features, k=15, pca=None, mode="connectivity", metric="cosine"):
    from sklearn.metrics import pairwise_distances
    pca = PCA(n_components=50)
    data_pca = pca.fit_transform(features.values)
    gene_correlation = 1 - pairwise_distances(data_pca, metric="cosine")
    return gene_correlation
    print("start features construct graph")
    if pca is not None:
        features = dopca(features, dim=pca).reshape(-1, 1)
    A = kneighbors_graph(features, k + 1, mode=mode, metric=metric, include_self=True)
    A = A.toarray()
    row, col = np.diag_indices_from(A)
    A[row, col] = 0
    fadj = sp.coo_matrix(A, dtype=np.float32)
    fadj = fadj + fadj.T.multiply(fadj.T > fadj) - fadj.multiply(fadj.T > fadj)
    return fadj#, nfadj


def compute_distance(coordinate_path,platform,scale_path=None):
    if platform == "10X":
        if coordinate_path.endswith('.tsv'):
            coordinate = pd.read_csv(coordinate_path, sep="\t")
            coordinate.columns = ["barcode", "in_tissue", "row", "col", "imagerow", "imagecol"]
            coordinate = coordinate.loc[:, ~coordinate.columns.str.contains("Unname")]
            coordinate = coordinate[coordinate['in_tissue'] == 1]
        elif coordinate_path.endswith('.csv'):
            coordinate = pd.read_csv(coordinate_path, sep=",",names=["barcode", "in_tissue", "row", "col", "imagerow", "imagecol"])
            coordinate = coordinate.loc[:, ~coordinate.columns.str.contains("Unname")]
            print(coordinate)
            coordinate = coordinate[coordinate['in_tissue'] == 1]
        else:
            raise ValueError("Unsupported file format. Only .tsv and .csv files are supported.")
        scale_file = read_json(scale_path)
        scale = scale_file["tissue_hires_scalef"]
        coordinate['imagecol'] = coordinate['imagecol'] * scale
        coordinate['imagerow'] = coordinate['imagerow'] * scale
        vector_X = np.array(coordinate['imagecol'])
        vector_Y = np.array(coordinate['imagerow'])
    elif platform == "HDST":
        if coordinate_path.endswith('.tsv'):
            coordinate = pd.read_csv(coordinate_path, sep="\t")
            coordinate = coordinate.loc[:, ~coordinate.columns.str.contains("Unname")]
            coordinate.columns = ['segment_px_x','segment_px_y']
        elif coordinate_path.endswith('.csv'):
            coordinate = pd.read_csv(coordinate_path, sep=",")
            coordinate = coordinate.loc[:, ~coordinate.columns.str.contains("Unname")]
            coordinate.columns = ['segment_px_x', 'segment_px_y']
        else:
            raise ValueError("Unsupported file format. Only .tsv and .csv files are supported.")
        vector_X = np.array(coordinate['segment_px_x'])
        vector_Y = np.array(coordinate['segment_px_y'])
    elif platform == "MERFISH":
        if coordinate_path.endswith('.tsv'):
            coordinate = pd.read_csv(coordinate_path, sep="\t")
            coordinate = coordinate.loc[:, ~coordinate.columns.str.contains("Unname")]
            coordinate.columns = ['segment_px_x','segment_px_y']
        elif coordinate_path.endswith('.csv'):
            coordinate = pd.read_csv(coordinate_path, sep=",")
            coordinate = coordinate.loc[:, ~coordinate.columns.str.contains("Unname")]
            coordinate.columns = ['segment_px_x', 'segment_px_y']
        else:
            raise ValueError("Unsupported file format. Only .tsv and .csv files are supported.")
        vector_X = np.array(coordinate['segment_px_x'])
        vector_Y = np.array(coordinate['segment_px_y'])
    dimensionality = len(vector_X)
    matrix = np.zeros((dimensionality, dimensionality))
    for i in range(dimensionality):
        target = np.array([vector_X[i], vector_Y[i]])
        for j in range(dimensionality):
            if j > i:
                other = np.array([vector_X[j], vector_Y[j]])
                distance = np.sqrt(np.sum(np.square(target - other)))
                matrix[i][j] = matrix[j][i] = distance
    return matrix
def genarate_adj_matrix(coordinate_path, platform, scale_path=None, k=3):
    if platform == "10X":
        spot_distance = compute_distance(coordinate_path, platform,scale_path)
    else:
        spot_distance = compute_distance(coordinate_path,platform)
    n = spot_distance.shape[0]
    adj_matrix = np.zeros((n, n), dtype=int)
    for i in range(n):
        idx = np.argsort(spot_distance[i])[1:k+1]
        adj_matrix[i, idx] = 1
    return adj_matrix


def find_tf_gene_bigdata(gene_tf_matrix_path,gene_expression_path,spacies):
    if spacies == "mouse":
        gene_tf_matrix = pd.read_csv(gene_tf_matrix_path + "mouse_tf_gene_matrix_change.csv")
        gene_tf_matrix.index = list(gene_tf_matrix['Unnamed: 0'])
        gene_tf_matrix = gene_tf_matrix.loc[:, ~gene_tf_matrix.columns.str.contains("Unname")]
        if gene_expression_path.endswith(".tsv"):
            count = pd.read_csv(gene_expression_path,sep="\t")
        else:
            count = pd.read_csv(gene_expression_path)
        count.index = list(count['Unnamed: 0'])
        count = count.loc[:, ~count.columns.str.contains("Unname")]
        filtered_columns = [col for col in gene_tf_matrix.columns if col in count.columns]
        filter_gene_tf = gene_tf_matrix[filtered_columns]
        filter_gene_tf.to_csv(str(Path(gene_expression_path).parent / "tf_gene_big_data.csv"))
    else:
        gene_tf_matrix = pd.read_csv(gene_tf_matrix_path + "human_tf_gene_matrix.csv")
        gene_tf_matrix.index = list(gene_tf_matrix['Unnamed: 0'])
        gene_tf_matrix = gene_tf_matrix.loc[:, ~gene_tf_matrix.columns.str.contains("Unname")]
        if gene_expression_path.endswith(".tsv"):
            count = pd.read_csv(gene_expression_path, sep="\t")
        else:
            count = pd.read_csv(gene_expression_path)

        filtered_columns = [col for col in gene_tf_matrix.columns if col in count.columns]
        filter_gene_tf = gene_tf_matrix[filtered_columns]
        filter_gene_tf.to_csv(str(Path(gene_expression_path).parent / "tf_gene_big_data.csv"))
