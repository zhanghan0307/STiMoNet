import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
from sklearn.metrics import auc as sk_auc
import scipy.sparse as sp


def enhanced_evaluate_auc_ap(embeddings, pos_edges, neg_edges):
    """改进的AUC/AP评估函数"""
    embeddings_norm = F.normalize(embeddings, p=2, dim=1)
    sim_matrix = torch.sigmoid(torch.mm(embeddings_norm, embeddings_norm.T))

    pos_scores = []
    for edge in pos_edges:
        if edge[0] < embeddings.shape[0] and edge[1] < embeddings.shape[0]:
            pos_scores.append(sim_matrix[edge[0], edge[1]].item())

    neg_scores = []
    for edge in neg_edges:
        if edge[0] < embeddings.shape[0] and edge[1] < embeddings.shape[0]:
            neg_scores.append(sim_matrix[edge[0], edge[1]].item())

    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return 0.5, 0.5, 0.5

    y_true = [1] * len(pos_scores) + [0] * len(neg_scores)
    y_score = pos_scores + neg_scores

    try:
        auc = roc_auc_score(y_true, y_score)
    except:
        auc = 0.5

    try:
        ap = average_precision_score(y_true, y_score)
    except:
        ap = 0.5

    try:
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        auprc = sk_auc(recall, precision)
    except:
        auprc = 0.5

    return auc, ap, auprc


def normalize_adj_tensor(adj, add_self_loops=True):
    """归一化邻接矩阵（Tensor版本）"""
    if add_self_loops:
        adj = adj + torch.eye(adj.size(0)).to(adj.device)

    rowsum = adj.sum(1)
    d_inv_sqrt = torch.pow(rowsum, -0.5).flatten()
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = torch.diag(d_inv_sqrt)

    adj_normalized = torch.mm(torch.mm(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)

    return adj_normalized


def create_adj_from_edges(num_nodes, edges):
    """从边列表创建邻接矩阵"""
    adj = torch.zeros((num_nodes, num_nodes))
    for edge in edges:
        if edge[0] < num_nodes and edge[1] < num_nodes:
            adj[edge[0], edge[1]] = 1
            adj[edge[1], edge[0]] = 1
    return adj
