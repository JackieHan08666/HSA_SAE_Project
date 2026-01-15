import torch
import torch.nn as nn
import torch.nn.functional as F

class Phase1Loss(nn.Module):
    def __init__(self, lambda_uniform=0.1):
        super().__init__()
        self.lambda_uniform = lambda_uniform
        # Cosine Embedding Loss 用于 maximize cosine similarity
        # input1, input2, target=1 (表示希望相似)
        self.cosine_loss = nn.CosineEmbeddingLoss(margin=0.0) 

    def forward(self, h_rec, h_target, z_imp):
        """
        Args:
            h_rec: 重构向量 [B, 768]
            h_target: 原始输入向量 [B, 768] (解决零空间陷阱)
            z_imp: 隐式部分的稀疏编码 [B, 5000]
        """
        # 1. Reconstruction Loss (Cosine Distance)
        # target=1 means we want them to be similar (angle=0)
        target_label = torch.ones(h_rec.size(0), device=h_rec.device)
        loss_recon = self.cosine_loss(h_rec, h_target, target_label)
        
        # 2. Uniformity Loss (Dead Neuron Prevention)
        # 计算每个隐式神经元在 Batch 内的平均激活值
        # 目标是让这个分布接近 target_mean (e.g., 0.02)
        avg_activation = z_imp.mean(dim=0) # [5000]
        target_activation = 0.02 # 期望有 2% 的激活率
        loss_uniform = F.mse_loss(avg_activation, torch.ones_like(avg_activation) * target_activation)
        
        total_loss = loss_recon + self.lambda_uniform * loss_uniform
        
        return total_loss, loss_recon, loss_uniform