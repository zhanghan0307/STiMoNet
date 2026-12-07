import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import silhouette_score
import umap
from sklearn.cluster import KMeans
from sklearn import metrics
from scipy.spatial.distance import cdist


def spatial_silhouette_score(spatial_coords, embeddings, cluster_labels):
    """结合空间和特征信息的轮廓系数"""
    from sklearn.preprocessing import StandardScaler

    feature_dist = cdist(embeddings, embeddings, 'euclidean')
    feature_dist = StandardScaler().fit_transform(feature_dist.reshape(-1, 1)).reshape(feature_dist.shape)

    spatial_dist = cdist(spatial_coords, spatial_coords, 'euclidean')
    spatial_dist = StandardScaler().fit_transform(spatial_dist.reshape(-1, 1)).reshape(spatial_dist.shape)

    alpha = 0.5  # 权重参数
    combined_dist = alpha * feature_dist + (1 - alpha) * spatial_dist

    n_samples = len(embeddings)
    silhouette_values = np.zeros(n_samples)

    for i in range(n_samples):
        same_cluster = cluster_labels == cluster_labels[i]
        same_cluster[i] = False
        if np.any(same_cluster):
            a_i = np.mean(combined_dist[i, same_cluster])
        else:
            a_i = 0

        other_clusters = []
        for label in np.unique(cluster_labels):
            if label != cluster_labels[i]:
                other_mask = cluster_labels == label
                if np.any(other_mask):
                    other_clusters.append(np.mean(combined_dist[i, other_mask]))

        b_i = np.min(other_clusters) if other_clusters else 0

        if max(a_i, b_i) > 0:
            silhouette_values[i] = (b_i - a_i) / max(a_i, b_i)
        else:
            silhouette_values[i] = 0

    return np.mean(silhouette_values)


def optimal_cluster_num(latent_feature, number_range, plot=False):
    K_2_max_cluster_number = []
    K_2_max_score = []

    latent_feature_umap2 = umap.UMAP(n_neighbors=5, min_dist=0.3, n_components=2).fit_transform(latent_feature)
    all_score = {}
    for k in list(range(number_range[0], number_range[1])):
        K_2 = KMeans(n_clusters=int(k)).fit(latent_feature_umap2)
        all_score[k] = metrics.calinski_harabasz_score(latent_feature_umap2, K_2.labels_)

    K_2_max_cluster_number = max(all_score.items(), key=lambda x: x[1])[0]
    K_2_max_score = max(all_score.items(), key=lambda x: x[1])[1]
    return K_2_max_cluster_number, K_2_max_score,latent_feature_umap2


def clustering(latent_feature, cluster_number=None, number_range=[2,7], plot_cluster_score=True):
    if cluster_number == None:
        cluster_number, _ ,latent_feature_umap2= optimal_cluster_num(latent_feature, number_range, plot_cluster_score)

    K_2 = KMeans(n_clusters=cluster_number).fit(latent_feature)
    cluster_label = np.hstack((np.array(list(range(latent_feature.shape[0]))).reshape(-1,1),K_2.labels_.reshape(-1,1)))

    return cluster_label,latent_feature_umap2

def evaluate_clustering_safe(embeddings):
    """安全的聚类评估函数，避免threadpoolctl错误"""
    try:
        import os
        original_env = {}
        env_vars = ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']
        for var in env_vars:
            original_env[var] = os.environ.get(var)
            os.environ[var] = '1'

        try:
            from sklearn.cluster import KMeans
            from sklearn.metrics import silhouette_score
        except ImportError:
            return [], -1, -1

        scores = []
        best_k, best_score = -1, -1

        if len(embeddings) < 5:
            return scores, best_k, best_score

        max_k = min(10, len(embeddings) // 2)  # 确保有足够的样本

        for k in range(2, max_k + 1):
            try:
                kmeans = KMeans(
                    n_clusters=k,
                    random_state=42,
                    n_init=10,
                    max_iter=300,
                    algorithm='full'  # 使用全量算法
                )
                labels = kmeans.fit_predict(embeddings)

                if len(np.unique(labels)) > 1:
                    score = silhouette_score(embeddings, labels)
                    scores.append((k, score))

                    if score > best_score:
                        best_score = score
                        best_k = k

            except Exception as e:
                print(f"  Warning: KMeans failed for k={k}: {e}")
                continue

        return scores, best_k, best_score

    except Exception as e:
        print(f"Error in clustering evaluation: {e}")
        return [], -1, -1

    finally:
        if 'original_env' in locals():
            for var, value in original_env.items():
                if value is not None:
                    os.environ[var] = value
                else:
                    os.environ.pop(var, None)


class ClusterConsistencyLoss(nn.Module):
    """聚类一致性损失"""

    def __init__(self, temperature=1.0, sample_weight=0.1):
        super().__init__()
        self.temperature = temperature
        self.sample_weight = sample_weight

    def forward(self, embeddings, previous_assignments=None):
        """
        embeddings: [N, d] 嵌入向量
        previous_assignments: 前一次迭代的聚类分配（可选）
        """
        pairwise_dist = torch.cdist(embeddings, embeddings, p=2)  # [N, N]

        cluster_loss = self._compute_sample_cluster_loss(pairwise_dist)

        consistency_loss = 0
        if previous_assignments is not None:
            consistency_loss = self._compute_assignment_consistency(
                embeddings, previous_assignments
            )

        total_loss = cluster_loss + consistency_loss * self.sample_weight

        return total_loss, cluster_loss, consistency_loss

    def _compute_sample_cluster_loss(self, pairwise_dist):
        """基于距离的样本级聚类损失"""
        N = pairwise_dist.shape[0]

        with torch.no_grad():
            k = min(10, N - 1)
            topk_values, _ = torch.topk(pairwise_dist, k=k + 1, largest=False, dim=1)
            intra_dist = topk_values[:, 1:].mean()  # 排除自身

        inter_dist = pairwise_dist.max()

        cluster_loss = intra_dist / (inter_dist + 1e-8)

        return cluster_loss

    def _compute_assignment_consistency(self, embeddings, prev_assignments):
        """聚类分配一致性损失"""
        current_similarity = F.cosine_similarity(
            embeddings.unsqueeze(1), embeddings.unsqueeze(0), dim=-1
        )

        prev_similarity = (prev_assignments.unsqueeze(1) == prev_assignments.unsqueeze(0)).float()

        consistency_loss = F.mse_loss(current_similarity, prev_similarity)

        return consistency_loss


class SilhouetteInspiredLoss(nn.Module):
    """受轮廓系数启发的损失函数"""

    def __init__(self, k_samples=10):
        super().__init__()
        self.k_samples = k_samples

    def forward(self, embeddings):
        """
        计算类似轮廓系数的损失
        目标：最大化（b - a）/ max(a, b)
        其中a是平均类内距离，b是平均最近类间距离
        """
        N = embeddings.shape[0]

        dist_matrix = torch.cdist(embeddings, embeddings, p=2)

        k = min(self.k_samples, N - 1)
        knn_dists, _ = torch.topk(dist_matrix, k=k + 1, largest=False, dim=1)

        a_i = knn_dists[:, 1:].mean(dim=1)  # [N]

        b_i = torch.zeros(N, device=embeddings.device)

        for i in range(N):
            mask = dist_matrix[i] > a_i[i]
            if mask.any():
                b_i[i] = dist_matrix[i][mask].min()
            else:
                b_i[i] = dist_matrix[i].max()

        s_i = (b_i - a_i) / torch.maximum(a_i, b_i)

        loss = -s_i.mean()

        return loss, s_i.mean().item()
