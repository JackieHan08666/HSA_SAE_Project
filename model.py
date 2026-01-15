import torch
import torch.nn as nn
import torch.nn.functional as F

class JumpReLU(torch.autograd.Function):
    """
    Straight-Through Estimator for JumpReLU.
    Forward: z = x * (x > theta)
    Backward: Gradients pass through if x > theta.
              Gradient for theta is approximated via Relaxed L0 logic in Loss,
              or via custom backward here if needed.
    """
    @staticmethod
    def forward(ctx, x, threshold):
        ctx.save_for_backward(x, threshold)
        mask = (x > threshold).float()
        return x * mask

    @staticmethod
    def backward(ctx, grad_output):
        x, threshold = ctx.saved_tensors
        # STE: 梯度只在激活区域回传
        mask = (x > threshold).float()
        grad_x = grad_output * mask
        
        # Theta Gradient: 
        # 这是一个关键的工程 Trick。
        # 标准 STE 对阈值的梯度通常为 0。
        # 我们在这里不处理阈值梯度，而是依靠 Loss 中的 Pseudo-L0 (Sigmoid) 来驱动阈值更新。
        grad_threshold = None 
        
        return grad_x, grad_threshold

class HSA_SAE(nn.Module):
    def __init__(self, 
                 cikm_sparse_weight,  # [30522, 768]
                 hidden_dim=30522, 
                 implicit_dim=5000):
        super().__init__()
        
        total_dim = hidden_dim + implicit_dim
        
        # ==========================================================
        # 1. Encoders (Dual Path: Text / Image)
        # ==========================================================
        # Explicit Part (Input -> 30522) + Implicit Part (Input -> 5000)
        self.img_enc = nn.Linear(768, total_dim)
        self.txt_enc = nn.Linear(768, total_dim)
        
        # [INIT FIX 1] Explicit Encoder: 直接加载 CIKM 稀疏头权重
        # CIKM weight is [30522, 768]. Linear weight is [Out, In]. Match!
        with torch.no_grad():
            self.img_enc.weight.data[:hidden_dim, :] = cikm_sparse_weight.clone()
            self.txt_enc.weight.data[:hidden_dim, :] = cikm_sparse_weight.clone()
            
            # Bias 初始化
            self.img_enc.bias.data.zero_()
            self.txt_enc.bias.data.zero_()
            # [INIT FIX 3] Implicit Bias: 正值初始化，防止死区
            self.img_enc.bias.data[hidden_dim:].fill_(0.01)
            self.txt_enc.bias.data[hidden_dim:].fill_(0.01)
            
            # Implicit Weight: 正交初始化
            nn.init.orthogonal_(self.img_enc.weight.data[hidden_dim:, :])
            nn.init.orthogonal_(self.txt_enc.weight.data[hidden_dim:, :])

        # ==========================================================
        # 2. Thresholds (Learnable)
        # ==========================================================
        # 初始化为极小值 0.0001，配合 Positive Bias 确保存活
        self.img_threshold = nn.Parameter(torch.ones(total_dim) * 0.0001)
        self.txt_threshold = nn.Parameter(torch.ones(total_dim) * 0.0001)

        # ==========================================================
        # 3. Shared Decoder (Total -> 768)
        # ==========================================================
        self.decoder = nn.Linear(total_dim, 768, bias=False)
        
        with torch.no_grad():
            # [INIT FIX 1] Explicit Decoder: 加载 CIKM 转置权重
            # CIKM [30522, 768] -> Decoder needs [768, 30522] -> Transpose!
            self.decoder.weight.data[:, :hidden_dim] = cikm_sparse_weight.t().clone()
            
            # Implicit Decoder: 正交初始化 + 模长缩放
            nn.init.orthogonal_(self.decoder.weight.data[:, hidden_dim:])
            # 缩放
            avg_norm = self.decoder.weight.data[:, :hidden_dim].norm(dim=0).mean()
            self.decoder.weight.data[:, hidden_dim:] *= (avg_norm * 0.1) # 稍微小一点，避免初始干扰太大

    def get_sparse_code(self, h_768, modality):
        """
        获取稀疏编码 z，用于分析 L0 和激活率
        """
        if 'image' in modality:
            z_pre = self.img_enc(h_768)
            threshold = self.img_threshold
        else:
            z_pre = self.txt_enc(h_768)
            threshold = self.txt_threshold
            
        # Inference Mode: Hard Threshold
        if not self.training:
            z = z_pre * (z_pre > threshold).float()
        else:
            # Training Mode (Phase 1): STE
            z = JumpReLU.apply(z_pre, threshold)
            
        return z, z_pre, threshold

    def forward(self, h_768, modality_list):
        # 支持 Batch 内混合模态 (虽然 DataLoader 是 Concat 的，但最好按 Batch 处理)
        # 为了高效，假设 Batch 内模态统一，或者通过 mask 处理。
        # 简单起见，这里假设 Dataset 返回的 batch 是一样的 modality，或者分别处理。
        # 实际上我们的 Dataset 是 Concat 的，所以一个 Batch 可能混合。
        
        # 更加健壮的写法：分别处理
        img_mask = torch.tensor(['image' in m for m in modality_list], device=h_768.device)
        txt_mask = ~img_mask
        
        z_out = torch.zeros(h_768.size(0), self.decoder.in_features, device=h_768.device)
        z_pre_out = torch.zeros_like(z_out)
        thresh_out = torch.zeros_like(z_out)
        
        if img_mask.any():
            z_pre_img = self.img_enc(h_768[img_mask])
            z_img = JumpReLU.apply(z_pre_img, self.img_threshold)
            z_out[img_mask] = z_img
            z_pre_out[img_mask] = z_pre_img
            thresh_out[img_mask] = self.img_threshold
            
        if txt_mask.any():
            z_pre_txt = self.txt_enc(h_768[txt_mask])
            z_txt = JumpReLU.apply(z_pre_txt, self.txt_threshold)
            z_out[txt_mask] = z_txt
            z_pre_out[txt_mask] = z_pre_txt
            thresh_out[txt_mask] = self.txt_threshold

        h_rec = self.decoder(z_out)
        
        return h_rec, z_out, z_pre_out, thresh_out