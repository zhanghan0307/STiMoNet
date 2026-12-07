import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import numpy as np

import pandas as pd
class GCNConv(nn.Module):
    """自定义的GCN层实现"""

    def __init__(self, in_channels, out_channels):
        super(GCNConv, self).__init__()
        self.linear = nn.Linear(in_channels, out_channels, bias=False)
        self.bias = nn.Parameter(torch.Tensor(out_channels))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, edge_index, edge_weight=None):
        if getattr(self, "legacy_linear", False):
            return self.linear(x) + self.bias
        # Incoming row-normalized aggregation of graph neighbours. The supplied
        # edge_index includes self-loops from the training pipeline.
        row, col = edge_index
        h = self.linear(x)
        out = torch.zeros_like(h)
        out.index_add_(0, row, h[col])
        degree = torch.bincount(row, minlength=x.size(0)).to(h.dtype).clamp_min(1)
        return out / degree[:, None] + self.bias
class EnhancedVGAE(nn.Module):
    """增强的VGAE，包含残差连接和层归一化"""

    def __init__(self, nfeat, nhid, nz, dropout=0.3, residual=True):
        super(EnhancedVGAE, self).__init__()

        self.gc1 = GCNConv(nfeat, nhid)
        self.bn1 = nn.BatchNorm1d(nhid)
        self.gc2 = GCNConv(nhid, nhid)
        self.bn2 = nn.BatchNorm1d(nhid)

        self.gc_mu = GCNConv(nhid, nz)
        self.gc_logvar = GCNConv(nhid, nz)

        self.residual = residual
        if residual:
            self.res_linear = nn.Linear(nfeat, nhid) if nfeat != nhid else nn.Identity()

        self.activation = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    init.zeros_(m.bias)
            elif isinstance(m, GCNConv):
                if hasattr(m, 'lin') and hasattr(m.lin, 'weight'):
                    init.xavier_uniform_(m.lin.weight)
                elif hasattr(m, 'weight'):
                    init.xavier_uniform_(m.weight)
                if hasattr(m, 'bias') and m.bias is not None:
                    init.zeros_(m.bias)

    def encode(self, x, edge_index):
        x1 = self.gc1(x, edge_index)
        x1 = self.bn1(x1)
        x1 = self.activation(x1)
        x1 = self.dropout(x1)

        x2 = self.gc2(x1, edge_index)
        x2 = self.bn2(x2)

        if self.residual:
            res = self.res_linear(x) if hasattr(self, 'res_linear') else 0
            x2 = x2 + res

        x2 = self.activation(x2)
        x2 = self.dropout(x2)

        mu = self.gc_mu(x2, edge_index)
        logvar = self.gc_logvar(x2, edge_index)

        return mu, logvar

    def reparameterize(self, mu, logvar,training):
        if training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu


    def forward(self, x, edge_index,training):
        mu, logvar = self.encode(x, edge_index)
        z = self.reparameterize(mu, logvar,training=training)
        return z, mu, logvar


class MultiHeadAttention(nn.Module):
    """多头注意力机制"""

    def __init__(self, nz, n_heads=4, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        assert nz % n_heads == 0, "nz must be divisible by n_heads"

        self.n_heads = n_heads
        self.head_dim = nz // n_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(nz, nz)
        self.k_proj = nn.Linear(nz, nz)
        self.v_proj = nn.Linear(nz, nz)

        self.out_proj = nn.Linear(nz, nz)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(nz)

    def forward(self, x, return_attention=False):
        batch_size, seq_len, _ = x.shape

        Q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)

        context = torch.matmul(attn_probs, V)

        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        output = self.out_proj(context)

        output = self.layer_norm(output + x)

        if return_attention:
            return output, attn_probs.mean(dim=1)  # 返回平均注意力权重
        return output, None


class ContrastiveLoss(nn.Module):
    """对比学习损失（InfoNCE）"""

    def __init__(self, temperature=0.07):
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, features1, features2):
        """
        features1, features2: [batch_size, feature_dim]
        假设两个视图的正样本是对应的
        """
        batch_size = features1.size(0)

        features1 = F.normalize(features1, dim=1)
        features2 = F.normalize(features2, dim=1)

        similarity_matrix = torch.matmul(features1, features2.T) / self.temperature

        labels = torch.arange(batch_size).to(features1.device)

        loss_1 = self.criterion(similarity_matrix, labels)
        loss_2 = self.criterion(similarity_matrix.T, labels)

        return (loss_1 + loss_2) / 2


class ImprovedSpatialSTiMoNet(nn.Module):
    def __init__(self, nfeat, nhid, nz, dropout=0.3, n_heads=4, use_pyg=False):
        super().__init__()
        self.use_pyg = use_pyg

        if nz % n_heads != 0:
            nz = (nz // n_heads) * n_heads
            print(f"Adjusted latent dimension to {nz} for multi-head attention")

        self.vgae_spa = EnhancedVGAE(nfeat, nhid, nz, dropout, residual=True)
        self.vgae_feat = EnhancedVGAE(nfeat, nhid, nz, dropout, residual=True)
        self.vgae_img = EnhancedVGAE(nfeat, nhid, nz, dropout, residual=True)

        self.vgae_com = EnhancedVGAE(nfeat, nhid, nz, dropout, residual=True)

        self.att_spec = MultiHeadAttention(nz, n_heads=n_heads)
        self.att_com = MultiHeadAttention(nz, n_heads=n_heads)
        self.att_final = MultiHeadAttention(nz, n_heads=n_heads)

        self.bn_spec = nn.BatchNorm1d(nz)
        self.bn_com = nn.BatchNorm1d(nz)
        self.bn_final = nn.BatchNorm1d(nz)

        self.feature_decoder = nn.Sequential(
            nn.Linear(nz, nhid),
            nn.BatchNorm1d(nhid),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(nhid, nfeat),
            nn.Sigmoid()
        )

        self.domain_classifier = nn.Sequential(
            nn.Linear(nz, nhid // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(nhid // 2, 3)  # 区分三个视角
        )


        self.contrastive_loss = ContrastiveLoss(temperature=0.07)

        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _adj_to_edge_index(self, adj):
        """将邻接矩阵转换为edge_index格式"""
        if isinstance(adj, torch.Tensor):
            if adj.dim() == 2:
                edge_index = adj.nonzero().t()
                return edge_index
            else:
                return adj
        else:
            if hasattr(adj, 'nonzero'):
                edge_index = torch.tensor(adj.nonzero(), dtype=torch.long)
                return edge_index
            else:
                n_nodes = adj.shape[0] if hasattr(adj, 'shape') else len(adj)
                return torch.combinations(torch.arange(n_nodes), r=2).t()

    def forward(self, x, adj_spa, adj_feat, adj_img,training):
        edge_index_spa = self._adj_to_edge_index(adj_spa)
        edge_index_feat = self._adj_to_edge_index(adj_feat)
        edge_index_img = self._adj_to_edge_index(adj_img)

        edge_index_spa = edge_index_spa.to(x.device)
        edge_index_feat = edge_index_feat.to(x.device)
        edge_index_img = edge_index_img.to(x.device)

        mu_sz, mu_s, log_s = self.vgae_spa(x, edge_index_spa,training=training)
        mu_fz, mu_f, log_f = self.vgae_feat(x, edge_index_feat,training=training)
        mu_iz, mu_i, log_i = self.vgae_img(x, edge_index_img,training=training)

        mu_spec_stack = torch.stack([mu_s, mu_f, mu_i], dim=1)  # [N, 3, nz]
        mu_spec_attn, _ = self.att_spec(mu_spec_stack)
        mu_spec = mu_spec_attn.mean(dim=1)  # 平均注意力输出
        mu_spec = self.bn_spec(mu_spec)

        mu_spec_z_stack = torch.stack([mu_sz, mu_fz, mu_iz], dim=1)
        mu_spec_z_attn, _ = self.att_spec(mu_spec_z_stack)
        mu_spec_z = mu_spec_z_attn.mean(dim=1)

        mu_csz, mu_cs, log_cs = self.vgae_com(x, edge_index_spa,training=training)
        mu_cfz, mu_cf, log_cf = self.vgae_com(x, edge_index_feat,training=training)
        mu_ciz, mu_ci, log_ci = self.vgae_com(x, edge_index_img,training=training)

        mu_com_stack = torch.stack([mu_cs, mu_cf, mu_ci], dim=1)
        mu_com_attn, _ = self.att_com(mu_com_stack)
        mu_com = mu_com_attn.mean(dim=1)
        mu_com = self.bn_com(mu_com)

        mu_com_z_stack = torch.stack([mu_csz, mu_cfz, mu_ciz], dim=1)
        mu_com_z_attn, _ = self.att_com(mu_com_z_stack)
        mu_com_z = mu_com_z_attn.mean(dim=1)


        mu_final_stack = torch.stack([mu_spec_z, mu_com_z], dim=1)
        mu_final_attn, attn_weights = self.att_final(mu_final_stack, return_attention=True)
        mu_final_z = mu_final_attn.mean(dim=1)
        mu_final_z = self.bn_final(mu_final_z)



        recon_x = self.feature_decoder(mu_final_z)

        logits = torch.matmul(mu_final_z, mu_final_z.T)


        domain_logits = self.domain_classifier(mu_final_z)

        loss_cons_spec = self._feature_consistency_loss([mu_s, mu_f, mu_i])

        loss_cons = (
                self._consistency_loss(mu_s, mu_com) +
                self._consistency_loss(mu_f, mu_com) +
                self._consistency_loss(mu_i, mu_com)
        )

        kl = (
                     self._kl_loss(mu_s, log_s) +
                     self._kl_loss(mu_f, log_f) +
                     self._kl_loss(mu_i, log_i) +
                     self._kl_loss(mu_cs, log_cs) +
                     self._kl_loss(mu_cf, log_cf) +
                     self._kl_loss(mu_ci, log_ci)
             ) / 6.0

        contrast_loss = 0
        specific_features = [mu_sz, mu_fz, mu_iz]  # 使用z而不是mu
        if len(specific_features) > 1:
            for i in range(len(specific_features)):
                for j in range(i + 1, len(specific_features)):
                    contrast_loss += self.contrastive_loss(specific_features[i], specific_features[j])
            contrast_loss = contrast_loss / 3.0

        domain_loss = self._domain_loss(domain_logits, x.size(0))

        return {
            "view_embeddings": {"spatial_specific": mu_sz, "feature_specific": mu_fz, "image_specific": mu_iz, "spatial_shared": mu_csz, "feature_shared": mu_cfz, "image_shared": mu_ciz, "specific": mu_spec_z, "shared": mu_com_z},
            "embedding": mu_final_z,  # 兼容原有代码
            "logits": logits,  # 图重构
            "recon_x": recon_x,  # 特征重构
            "attn_weights": attn_weights,
            "loss_cons_spec": loss_cons_spec,
            "loss_cons": loss_cons,
            "kl": kl,
            "contrast_loss": contrast_loss,
            "domain_loss": domain_loss,
            "specific_features": [mu_s, mu_f, mu_i],
            "common_features": [mu_cs, mu_cf, mu_ci]
        }

    def _feature_consistency_loss(self, mu_list, temperature=0.1):
        """改进的特征一致性损失"""
        if len(mu_list) < 2:
            return torch.tensor(0.0).to(mu_list[0].device)

        mu_list = [F.normalize(mu, p=2, dim=1) for mu in mu_list]
        n_views = len(mu_list)
        total_loss = 0.0
        cnt = 0

        for i in range(n_views):
            for j in range(i + 1, n_views):
                sim_matrix = torch.mm(mu_list[i], mu_list[j].T) / temperature
                batch_size = mu_list[i].size(0)

                labels = torch.arange(batch_size).to(mu_list[i].device)

                loss_i2j = F.cross_entropy(sim_matrix, labels)
                loss_j2i = F.cross_entropy(sim_matrix.T, labels)

                total_loss += (loss_i2j + loss_j2i) / 2
                cnt += 1

        return total_loss / cnt if cnt > 0 else torch.tensor(0.0).to(mu_list[0].device)

    def _consistency_loss(self, mu1, mu2):
        """两个特征分布的一致性损失"""
        mu1 = F.normalize(mu1, p=2, dim=1)
        mu2 = F.normalize(mu2, p=2, dim=1)

        mse_loss = F.mse_loss(mu1, mu2)

        cos_sim = torch.cosine_similarity(mu1, mu2, dim=1).mean()
        cos_loss = 1.0 - cos_sim

        return mse_loss + 0.5 * cos_loss

    def _kl_loss(self, mu, logvar):
        """KL散度损失"""
        return -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))

    def _domain_loss(self, domain_logits, batch_size):
        """领域分类损失"""
        if batch_size % 3 == 0:
            samples_per_view = batch_size // 3
            domain_labels = torch.cat([
                torch.zeros(samples_per_view, dtype=torch.long),  # 空间视角
                torch.ones(samples_per_view, dtype=torch.long),  # 特征视角
                torch.ones(samples_per_view, dtype=torch.long) * 2  # 图像视角
            ]).to(domain_logits.device)
        else:
            domain_labels = torch.randint(0, 3, (batch_size,)).to(domain_logits.device)

        return F.cross_entropy(domain_logits, domain_labels)

    def compute_losses(self, outputs, x, adj_list, epoch=0, spatial_coords=None, graph_mask=None):
        """计算总损失"""
        gamma_contrast = min(1.0, epoch / 10)  # 逐步增加对比损失权重
        gamma_consistency = max(0.1, 1.0 - epoch / 50)  # 逐步减少一致性损失权重

        recon_loss = F.mse_loss(outputs["recon_x"], x)

        adj_pred = outputs["logits"]
        if len(adj_list) > 0 and adj_list[0] is not None:
            pos_weight = torch.tensor([
                (adj_list[0].size(0) ** 2 - adj_list[0].sum()) / max(adj_list[0].sum(), 1)
            ]).to(x.device)

            if graph_mask is None:
                graph_loss = F.binary_cross_entropy_with_logits(
                    adj_pred, adj_list[0], pos_weight=pos_weight)
            else:
                target = adj_list[0][graph_mask]
                weight = (target.numel() - target.sum()) / target.sum().clamp_min(1)
                graph_loss = F.binary_cross_entropy_with_logits(
                    adj_pred[graph_mask], target, pos_weight=weight)
        else:
            graph_loss = torch.tensor(0.0).to(x.device)

        spatial_loss = torch.tensor(0.0).to(x.device)
        if spatial_coords is not None:
            spatial_loss = self._spatial_smoothness_loss(outputs["embedding"], spatial_coords)

        total_loss = (
                recon_loss * 1.0 +
                graph_loss * 1.0 +
                outputs["kl"] * 0.1 +
                outputs["loss_cons_spec"] * 0.5 * gamma_consistency +
                outputs["loss_cons"] * 0.3 * gamma_consistency +
                outputs["contrast_loss"] * 0.2 * gamma_contrast +
                outputs["domain_loss"] * 0.1 * (1 - gamma_contrast) +
                spatial_loss * 0.05
        )

        return total_loss

    def _spatial_smoothness_loss(self, z, spatial_coords, sigma=1.0):
        """空间平滑性损失"""
        N = z.size(0)

        coord_diff = spatial_coords.unsqueeze(1) - spatial_coords.unsqueeze(0)  # [N, N, 2]
        spatial_dist = torch.norm(coord_diff, dim=2)  # [N, N]

        z_normalized = F.normalize(z,p=2, dim=1)
        feature_sim = torch.mm(z_normalized, z_normalized.T)  # [N, N]

        weights = torch.exp(-spatial_dist.pow(2) / (2 * sigma ** 2))

        loss = torch.mean((1 - feature_sim) * weights)

        return loss
