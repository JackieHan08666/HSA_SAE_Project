import argparse
import torch
import torch.optim as optim
from tqdm import tqdm
import os
import numpy as np

from dataset import create_dataloaders
from model import HSA_SAE
from loss import Phase1Loss

def load_cikm_weights(ckpt_path, device):
    """
    从 Lightning Checkpoint 加载 CIKM 的稀疏头权重
    """
    print(f"Loading CIKM weights from {ckpt_path}...")
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    
    # 处理可能的嵌套字典结构
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # [FIX] 根据报错日志，正确的 Key 是这个
    target_key = "model.single_vocab_projector.weight"
    
    if target_key not in state_dict:
        # 如果还是找不到，打印所有包含 'vocab' 的 key 供调试
        vocab_keys = [k for k in state_dict.keys() if "vocab" in k]
        raise KeyError(f"Could not find {target_key} in checkpoint.\nFound related keys: {vocab_keys}")
    
    weight = state_dict[target_key] # Should be [30522, 768]
    print(f"Loaded Sparse Anchor Weight: {weight.shape} (Key: {target_key})")
    
    return weight.to(device)

def validate(model, val_loader, device, hidden_dim=30524):
    model.eval()
    total_sim = 0
    total_l0 = 0
    imp_active_counts = torch.zeros(5000, device=device)
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validating"):
            h_768 = batch['h_768'].to(device)
            modality_list = batch['modality']
            
            # Forward
            h_rec, z_out, _, _ = model(h_768, modality_list)
            
            # 1. Cosine Similarity (Reconstruction Quality)
            sim = torch.nn.functional.cosine_similarity(h_rec, h_768).mean()
            total_sim += sim.item()
            
            # 2. Implicit L0
            z_imp = z_out[:, hidden_dim:] # [B, 5000]
            l0 = (z_imp > 0).float().sum(dim=1).mean()
            total_l0 += l0.item()
            
            # 3. Dead Neuron Stats
            imp_active_counts += (z_imp > 0).float().sum(dim=0)
            
    avg_sim = total_sim / len(val_loader)
    avg_l0 = total_l0 / len(val_loader)
    dead_rate = (imp_active_counts == 0).float().mean().item()
    
    print(f"\n[VAL] Sim: {avg_sim:.4f} | Avg Imp L0: {avg_l0:.1f} | Dead Rate: {dead_rate:.2%}")
    return avg_sim

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Path to LMDB folder")
    parser.add_argument("--ckpt_path", type=str, required=True, help="Path to CIKM .ckpt")
    parser.add_argument("--save_dir", type=str, default="./checkpoints_phase1")
    parser.add_argument("--backbone", type=str, default="blip")
    parser.add_argument("--dataset", type=str, default="mscoco")
    parser.add_argument("--batch_size", type=int, default=2048) # 大 Batch
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()
    
    device = torch.device("cuda:6" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 1. Load Data
    train_loader, val_loader = create_dataloaders(args)
    
    # 2. Load CIKM Weights
    cikm_weight = load_cikm_weights(args.ckpt_path, device)
    
    # 3. Init Model
    # [FIX] 动态获取词表大小 (30524)，而不是硬编码 30522
    vocab_size = cikm_weight.shape[0]
    print(f"Detected Vocab Size: {vocab_size}")
    
    model = HSA_SAE(cikm_weight, hidden_dim=vocab_size).to(device)
    
    # [CRITICAL] Freeze Explicit Decoder
    # Decoder weight shape: [768, 35522]. First 30522 columns are explicit.
    # PyTorch 无法直接冻结 Tensor 的一部分，需要通过 Hook 梯度置零或手动将梯度置零
    # 简单方法：在 Optimizer 中只传入可训练参数
    
    # 筛选参数
    trainable_params = []
    
    # Encoders: 全部可训
    trainable_params += list(model.img_enc.parameters())
    trainable_params += list(model.txt_enc.parameters())
    trainable_params += [model.img_threshold, model.txt_threshold]
    
    # Decoder: 需要特别处理
    # 我们不仅要冻结 Explicit 部分，还要训练 Implicit 部分。
    # 方案：让 optimizer 优化整个 decoder，但在 step 前手动把 explicit 部分的梯度置零
    trainable_params += list(model.decoder.parameters()) 
    
    optimizer = optim.AdamW(trainable_params, lr=args.lr)
    criterion = Phase1Loss()
    
    # 4. Training Loop
    print(f"Start Training Phase 1 for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch in pbar:
            h_768 = batch['h_768'].to(device)
            modality = batch['modality']
            
            optimizer.zero_grad()
            
            h_rec, z_out, _, _ = model(h_768, modality)
            
            z_imp = z_out[:, 30522:]
            loss, l_rec, l_uni = criterion(h_rec, h_768, z_imp)
            
            loss.backward()
            
            # [CRITICAL] Manually Zero-out Gradients for Explicit Decoder
            # 使用 model.img_enc.out_features - 5000 来计算显式维度，或者直接用 vocab_size
            explicit_dim = model.decoder.in_features - 5000 # 或者直接用 30524
            
            if model.decoder.weight.grad is not None:
                model.decoder.weight.grad[:, :explicit_dim] = 0.0
            
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({"Loss": f"{loss.item():.4f}", "Rec": f"{l_rec.item():.4f}"})
            
        # Validation
        # 传入实际的 vocab_size
        val_sim = validate(model, val_loader, device, hidden_dim=vocab_size)
        
        # Save Checkpoint
        torch.save(model.state_dict(), os.path.join(args.save_dir, f"phase1_epoch_{epoch+1}.pth"))

    print("Phase 1 Training Completed.")

if __name__ == "__main__":
    main()