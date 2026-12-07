import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics  import accuracy_score,auc
from sklearn.metrics import f1_score
from sklearn.metrics import precision_recall_curve


def normalize_adj(adj):
    adj = adj + torch.eye(adj.size(0), device=adj.device)
    deg = adj.sum(1)
    d_inv = torch.pow(deg, -0.5)
    d_inv[torch.isinf(d_inv)] = 0.
    D = torch.diag(d_inv)
    return D @ adj @ D


def reconstruction_loss(logits, adj_label, pos_weight):
    if adj_label.is_sparse:
        adj_label = adj_label.to_dense()
    return F.binary_cross_entropy_with_logits(
        logits.reshape(-1),
        adj_label.reshape(-1),
        pos_weight=pos_weight
    )


def kl_loss(mu, logvar):
    return -0.5 * torch.mean(
        torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    )


def build_labels(z_all, sizes=None):
    """
    为 z_all 中不同来源的 embedding 构建标签。

    参数:
        z_all: torch.Tensor, shape=[N_total, z_dim]
        sizes: list, 每个部分的长度，例如 [len(z_s), len(z_f), len(z_i)]

    返回:
        labels: torch.LongTensor, shape=[N_total], 标签值为 0,1,2
    """
    if sizes is None:
        raise ValueError("请提供每个 embedding 部分的长度，例如 [len(z_s), len(z_f), len(z_i)]")

    labels_list = []
    for i, size in enumerate(sizes):
        labels_list.append(torch.full((size,), i, dtype=torch.long, device=z_all.device))

    labels = torch.cat(labels_list, dim=0)
    return labels
def kl_anneal(epoch, warmup=200):
    return 0.2 * min(1.0, epoch / warmup)


@torch.no_grad()
def evaluate_auc_ap(mu, edges_pos, edges_neg):
    scores = torch.sigmoid(mu @ mu.t()).cpu().numpy()

    pos = [scores[i, j] for i, j in edges_pos]
    neg = [scores[i, j] for i, j in edges_neg]

    preds = np.hstack([pos, neg])
    labels = np.hstack([np.ones(len(pos)), np.zeros(len(neg))])
    precision, recall, _ = precision_recall_curve(labels, preds)
    auprc = auc(recall, precision)

    return (
        roc_auc_score(labels, preds),
        average_precision_score(labels, preds),
        auprc
    )
