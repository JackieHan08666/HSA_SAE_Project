import torch
from torch.utils.data import Dataset
import lmdb
import pickle
import numpy as np
import os

class LMDBDataset(Dataset):
    def __init__(self, lmdb_path, mode="train"):
        """
        Args:
            lmdb_path (str): Path to the LMDB folder (e.g., "..._text.lmdb")
            mode (str): 'train' or 'eval'.
        """
        self.lmdb_path = lmdb_path
        self.mode = mode
        self.env = None
        
        # 预先获取 keys 列表，避免每次遍历
        temp_env = lmdb.open(lmdb_path, readonly=True, lock=False)
        with temp_env.begin() as txn:
            self.keys = [key for key, _ in txn.cursor()]
        temp_env.close()
        
        print(f"[{mode.upper()}] Loaded {len(self.keys)} samples from {os.path.basename(lmdb_path)}")

    def _init_db(self):
        # 延迟初始化: 在 Worker 进程中打开 LMDB，防止多进程死锁
        self.env = lmdb.open(self.lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        if self.env is None:
            self._init_db()

        key = self.keys[index]
        with self.env.begin(write=False) as txn:
            byteflow = txn.get(key)
        
        data = pickle.loads(byteflow)
        
        # 提取 Phase 1 所需的核心数据
        # Input: 768维原始向量 (BLIP Output)
        if 'image_embeds' in data:
            h_768 = torch.from_numpy(data['image_embeds']).float()
            modality = 'image'
        else:
            h_768 = torch.from_numpy(data['text_embeds']).float()
            modality = 'text'

        # Target: 768维用于重构 Loss (解决零空间问题)
        # 注意: 这里的 Target 就是 Input 本身
        
        # Target: 256维用于监控投影对齐度 (Validation Metric)
        h_256 = torch.from_numpy(data['dense_feat_256']).float()

        return {
            "h_768": h_768,      # Input & Reconstruction Target
            "h_256": h_256,      # Validation Target
            "modality": modality,
            "id": key.decode('ascii')
        }

def create_dataloaders(args):
    """
    创建训练和验证的 DataLoader
    """
    # 1. Train Sets
    train_txt_db = os.path.join(args.data_dir, f"{args.backbone}_{args.dataset}_train_text.lmdb")
    train_img_db = os.path.join(args.data_dir, f"{args.backbone}_{args.dataset}_train_image.lmdb")
    
    ds_train_txt = LMDBDataset(train_txt_db, mode="train")
    ds_train_img = LMDBDataset(train_img_db, mode="train")
    # 混合图文数据
    ds_train = torch.utils.data.ConcatDataset([ds_train_txt, ds_train_img])

    # 2. Val Sets (为了速度，只验证 Test 集或 Val 集)
    val_txt_db = os.path.join(args.data_dir, f"{args.backbone}_{args.dataset}_test_text.lmdb")
    val_img_db = os.path.join(args.data_dir, f"{args.backbone}_{args.dataset}_test_image.lmdb")
    
    ds_val_txt = LMDBDataset(val_txt_db, mode="eval")
    ds_val_img = LMDBDataset(val_img_db, mode="eval")
    ds_val = torch.utils.data.ConcatDataset([ds_val_txt, ds_val_img])

    # 3. Loaders
    train_loader = torch.utils.data.DataLoader(
        ds_train, batch_size=args.batch_size, shuffle=True, 
        num_workers=args.num_workers, pin_memory=True, prefetch_factor=2
    )
    
    val_loader = torch.utils.data.DataLoader(
        ds_val, batch_size=args.batch_size * 2, shuffle=False, 
        num_workers=args.num_workers, pin_memory=True
    )

    return train_loader, val_loader