import random

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csr_matrix

def sparse_to_tuple(sparse_mx):
    if not sp.isspmatrix_coo(sparse_mx):
        sparse_mx = sparse_mx.tocoo()
    coords = np.vstack((sparse_mx.row,sparse_mx.col)).transpose()
    values = sparse_mx.data
    shape = sparse_mx.shape
    return coords, values, shape

def preprocess_graph(adj):
    """
    将邻接矩阵转换为带有自环的形式、计算归一化的邻接矩阵，并将结果转换为元祖格式。
    输入：
      adj：图的邻接矩阵，通常是一个稀疏矩阵（scipy.sparse格式）
    输出：
      返回一个归一化的邻接矩阵，表示为元祖格式(values,indices,shape)，适合用于深度框架
    """
    adj = sp.coo_matrix(adj)
    adj_ = adj + sp.eye(adj.shape[0])
    rowsum = np.array(adj_.sum(1))
    degree_mat_inv_sqrt = sp.diags(np.power(rowsum,-0.5).flatten())
    adj_normalized = adj_.dot(degree_mat_inv_sqrt).transpose().dot(degree_mat_inv_sqrt).tocoo()
    return sparse_to_tuple(adj_normalized)

def mask_test_edges(adj):
    np.random.seed(42)
    adj = adj - sp.dia_matrix((adj.diagonal()[np.newaxis,:],[0]),shape=adj.shape)
    adj.eliminate_zeros()
    assert np.diag(adj.todense()).sum() == 0

    adj_triu = sp.triu(adj)
    adj_tuple = sparse_to_tuple(adj_triu)
    edges = adj_tuple[0]
    edges_all = sparse_to_tuple(adj)[0]
    num_test = int(np.floor(edges.shape[0] / 10.))
    num_val = int(np.floor(edges.shape[0] / 20.))

    all_edge_idx = list(range(edges.shape[0]))
    np.random.shuffle(all_edge_idx)
    val_edge_idx = all_edge_idx[:num_val]
    test_edge_idx = all_edge_idx[num_val:(num_val + num_test)]
    test_edges = edges[test_edge_idx]
    val_edges = edges[val_edge_idx]
    train_edges = np.delete(edges,np.hstack([test_edge_idx,val_edge_idx]),axis=0)

    def ismember(a,b,tol = 5):
        rows_close = np.all(np.round(a - b[:,None],tol)==0,axis=-1)
        return np.any(rows_close)

    test_edges_false = []
    while len(test_edges_false) < len(test_edges):
        idx_i = np.random.randint(0, adj.shape[0])
        idx_j = np.random.randint(0, adj.shape[0])
        if idx_i == idx_j:
            continue
        if ismember([idx_i, idx_j], edges_all):
            continue
        if test_edges_false:
            if ismember([idx_j, idx_i], np.array(test_edges_false)):
                continue
            if ismember([idx_i, idx_j], np.array(test_edges_false)):
                continue
        test_edges_false.append([idx_i, idx_j])

    val_edges_false = []
    while len(val_edges_false) < len(val_edges):
        idx_i = np.random.randint(0, adj.shape[0])
        idx_j = np.random.randint(0, adj.shape[0])
        if idx_i == idx_j:
            continue
        if ismember([idx_i, idx_j], train_edges):
            continue
        if ismember([idx_j, idx_i], train_edges):
            continue
        if ismember([idx_i, idx_j], val_edges):
            continue
        if ismember([idx_j, idx_i], val_edges):
            continue
        if val_edges_false:
            if ismember([idx_j, idx_i], np.array(val_edges_false)):
                continue
            if ismember([idx_i, idx_j], np.array(val_edges_false)):
                continue
        val_edges_false.append([idx_i, idx_j])

    assert ~ismember(test_edges_false, edges_all)
    assert ~ismember(val_edges_false, edges_all)
    assert ~ismember(val_edges, train_edges)
    assert ~ismember(test_edges, train_edges)
    assert ~ismember(val_edges, test_edges)

    data = np.ones(train_edges.shape[0])

    adj_train = sp.csr_matrix((data, (train_edges[:, 0], train_edges[:, 1])), shape=adj.shape)
    adj_train = adj_train + adj_train.T

    return adj_train, train_edges, val_edges, val_edges_false, test_edges, test_edges_false

def add_random_edges(matrix, proportion=0.01):
    """
    随机添加边到一个稀疏矩阵中
    :param matrix: scipy.sparse.csr_matrix 稀疏矩阵
    :param proportion: float 要添加的边的比例，例如 0.01 表示添加 1% 的边
    :return: scipy.sparse.csr_matrix 带有新边的矩阵
    """
    num_edges = int(proportion * matrix.shape[0])
    print(num_edges)

    possible_edges = np.array(np.where(matrix.toarray() == 0)).T
    selected_edges = possible_edges[np.random.choice(possible_edges.shape[0], num_edges, replace=False)]

    row, col = selected_edges[:, 0], selected_edges[:, 1]
    data = np.ones(num_edges)  # 添加边的值设为 1
    additional_edges = csr_matrix((data, (row, col)), shape=matrix.shape)

    new_matrix = matrix + additional_edges

    return new_matrix

def random_remove_edges(adj_matrix, percentage):
    """
    随机删除邻接矩阵中指定百分比的边

    参数:
    adj_matrix (np.ndarray): 邻接矩阵 (方阵)
    percentage (float): 要删除的边的百分比 (0 到 1 之间)

    返回:
    np.ndarray: 更新后的邻接矩阵
    """
    random.seed(48)
    if percentage < 0 or percentage > 1:
        raise ValueError("Percentage must be between 0 and 1")

    adj_matrix = np.array(adj_matrix)

    n = adj_matrix.shape[0]

    edges = np.argwhere(adj_matrix > 0)

    num_edges_to_remove = int(len(edges) * percentage)

    edges_to_remove = edges[np.random.choice(edges.shape[0], num_edges_to_remove, replace=False)]

    for edge in edges_to_remove:
        adj_matrix[edge[0], edge[1]] = 0
        adj_matrix[edge[1], edge[0]] = 0  # 如果是无向图，确保对称性

    return adj_matrix
