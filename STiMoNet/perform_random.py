import numpy as np
import pandas as pd
from .create_random_walk_matrix import create_rw_matrix
from tqdm import tqdm
from .preprocessing import *
def rowNorm(A):
    sum_i = []  # 每行元素的和
    for i in range(A.shape[0]):
        sum_t = 0
        for j in range(A.shape[1]):
            sum_t = sum_t + A[i][j]
        sum_i.append(sum_t)
    M_norm = np.zeros((A.shape[0], A.shape[1]))  # 定义新的行归一化矩阵
    for i in range(M_norm.shape[0]):
        for j in range(M_norm.shape[1]):
            if sum_i[i] != 0:
                M_norm[i][j] = A[i][j] / sum_i[i]
            else:
                M_norm[i][j] = 0
    return M_norm

def perform(l_r_file_path,gene_expression_path,tf_gene_weight_path,pathway_file_path,spacies,arf=0.6):
    random_walk_matrix,gene_expression,l_r_matrix,seed_number = create_rw_matrix(l_r_file_path, gene_expression_path, tf_gene_weight_path,
                                                   pathway_file_path, spacies=spacies)
    big_matrix = random_walk_matrix
    np.fill_diagonal(big_matrix.values,0)
    big_matrix = rowNorm(big_matrix)
    big_matrix = np.matrix(big_matrix)
    V_number = len(big_matrix)

    np.random.seed(42)
    print("执行随机游走算法：")
    cycle = 200  # ，每轮进行30次循环
    M_r = None
    for i in tqdm(range(seed_number)):
        seed_vector = np.zeros((V_number, 1))
        seed_vector[i] = 1
        v0 = seed_vector
        vPk = np.zeros((len(v0),1))
        for j in range(cycle):
            old_vPk = vPk
            vPk = (1 - arf) * np.dot(big_matrix.T, vPk) + arf * v0
            vd = vPk - old_vPk
            y = np.linalg.norm(vd)
            if y < (1E-6):
                break
        if M_r is None:
            M_r = vPk.copy()
        else:
            M_r = np.hstack((M_r,vPk))
    M_r = pd.DataFrame(M_r)
    print(M_r)
    print("随机游走结束！")
    spot_gene_tf_pathway = M_r.tail(V_number-seed_number).T
    spot_gene_tf_pathway.columns = [n for n in range(spot_gene_tf_pathway.shape[1])]
    return spot_gene_tf_pathway
