from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import average_precision_score
from sklearn.metrics  import accuracy_score
from sklearn import metrics
import numpy as np
import copy
import pandas as pd
import torch.nn.functional as F
import torch
from scipy.special import expit

class select_optimal_threshold():
    def __init__(self, edges_pos, edges_neg):
        self.edges_pos = edges_pos
        self.edges_neg = edges_neg

    def select(self, emb):

        def sigmoid(x):
            return 1 / (1 + np.exp(-x))

        embeddings_norm = F.normalize(emb, p=2, dim=1)
        adj_rec = torch.sigmoid(torch.mm(embeddings_norm, embeddings_norm.T)).cpu().numpy()
        preds = []
        pos = []
        for e in self.edges_pos:
            preds.append(adj_rec[e[0], e[1]])

        preds_neg = []
        neg = []
        for e in self.edges_neg:
            preds_neg.append(adj_rec[e[0], e[1]])

        labels_all = np.hstack([np.ones(len(preds)), np.zeros(len(preds))])

        all_acc_score = {}
        max_acc_score = 0
        optimal_threshold = 0
        for threshold in np.arange(0.01,1,0.005):
            preds_all = np.hstack([preds, preds_neg])
            preds_all = (preds_all>threshold).astype('int')
            acc_score = accuracy_score(labels_all, preds_all)
            all_acc_score[threshold] = acc_score
            if acc_score > max_acc_score:
                max_acc_score = acc_score
                optimal_threshold = threshold

        for i in range(0, adj_rec.shape[0]):
            adj_rec[i,i] = 0

        adj_rec_1 = copy.deepcopy(adj_rec)
        adj_rec_1 = (adj_rec_1>optimal_threshold).astype('int')
        for j in range(0, adj_rec_1.shape[0]):
            adj_rec_1[j,j] = 0

        def add_limit(adj_rec, adj_rec_1, top_num, type):
            adj_rec_new_tmp = copy.deepcopy(adj_rec)
            for z in range(0, adj_rec_new_tmp.shape[0]):
                tmp = adj_rec_new_tmp[z,:]
                adj_rec_new_tmp[z,:] = (adj_rec_new_tmp[z,:] >= np.sort(tmp)[-top_num]).astype('int')
            adj_rec_new = adj_rec_1 + adj_rec_new_tmp
            adj_rec_new = (adj_rec_new == 2).astype('int')
            adj_rec_new = adj_rec_new + adj_rec_new.T
            if type == 'union':  #并集：重构的网络中每个细胞至少是n条边连接
                adj_rec_new = (adj_rec_new != 0).astype('int')
            elif type == 'intersection':  #交集：重构的网络中每个细胞连接的细胞一定在它的top n中，这样可能存在一些细胞没有连接
                adj_rec_new = (adj_rec_new == 2).astype('int')
            return adj_rec_new

        adj_rec_2 = add_limit(adj_rec, adj_rec_1, 3, 'union')
        adj_rec_3 = add_limit(adj_rec, adj_rec_1, 5, 'intersection')

        print((adj_rec_1==adj_rec_1.T).all())
        print((adj_rec_2==adj_rec_2.T).all())
        print((adj_rec_2==adj_rec_2.T).all())
        print((adj_rec_2==adj_rec_3).all())

        return adj_rec, adj_rec_1, adj_rec_2, adj_rec_3, all_acc_score, max_acc_score, optimal_threshold

def write_csv_matrix(matrix, filename, ifindex=False, ifheader=True, rownames=None, colnames=None, transpose=False):
    if transpose:
        matrix = matrix.T
        rownames, colnames = colnames, rownames
        ifindex, ifheader = ifheader, ifindex

    pd.DataFrame(matrix, index=rownames, columns=colnames).to_csv(filename+'.csv', index=ifindex, header=ifheader)
