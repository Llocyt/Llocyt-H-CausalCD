import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
import json
import os

class HCausalDataset(Dataset):
    # 🔴 新增参数: school_encoder
    def __init__(self, country, mode='train', root_dir='./data/final_data_full', device='cpu', school_encoder=None):
        self.device = device
        self.mode = mode
        
        # ... (加载配置和读取CSV代码不变) ...
        info_path = os.path.join(root_dir, 'dataset_info.json')
        with open(info_path, 'r') as f: self.meta = json.load(f)
        self.item_cols = self.meta['col_names']['items']
        self.shortcut_cols = self.meta['col_names']['shortcuts']
        self.causal_cols = self.meta['col_names']['causals']
        self.school_col = self.meta['col_names']['school_id']
        
        file_path = os.path.join(root_dir, country, f'{mode}.csv')
        self.df = pd.read_csv(file_path)
        
        # ... (特征归一化代码不变) ...
        self.X_shortcut = self.df[self.shortcut_cols].values.astype(np.float32)
        self.X_causal = self.df[self.causal_cols].values.astype(np.float32)
        self.scaler_s = StandardScaler()
        self.scaler_c = StandardScaler()
        self.norm_shortcut = self.scaler_s.fit_transform(self.X_shortcut)
        self.norm_causal = self.scaler_c.fit_transform(self.X_causal)

        # 🔴 核心修改：统一学校编码
        if school_encoder is None:
            # 如果是训练集，自己建立编码器
            self.school_encoder = LabelEncoder()
            self.school_ids = self.school_encoder.fit_transform(self.df[self.school_col])
        else:
            # 如果是验证集，使用传入的编码器
            self.school_encoder = school_encoder
            # 处理未知学校 (Unseen Schools)
            # 找到所有已知学校
            known_schools = set(self.school_encoder.classes_)
            # 将 DataFrame 中的未知学校替换为已知学校中的某一个(比如第0个)，或者标记为特殊值
            # 为了不报错，我们将未知学校的学生 ID 设为 -1 (稍后过滤) 或者映射到 0 (当作默认学校)
            # 这里我们采用更稳妥的方法：只保留已知学校的学生
            
            mask = self.df[self.school_col].isin(known_schools)
            if (~mask).sum() > 0:
                print(f"   ⚠️ Warning: Dropping {(~mask).sum()} students from unseen schools in {mode} set.")
                self.df = self.df[mask].reset_index(drop=True)
                # 同步更新特征
                self.norm_shortcut = self.norm_shortcut[mask]
                self.norm_causal = self.norm_causal[mask]
            
            self.school_ids = self.school_encoder.transform(self.df[self.school_col])
        
        # ... (转 Tensor 代码不变) ...
        self.responses = torch.tensor(self.df[self.item_cols].values, dtype=torch.double).to(device)
        self.feat_shortcut = torch.tensor(self.norm_shortcut, dtype=torch.double).to(device)
        self.feat_causal = torch.tensor(self.norm_causal, dtype=torch.double).to(device)
        self.school_idx = torch.tensor(self.school_ids, dtype=torch.long).to(device)
        self.student_idx = torch.arange(len(self.df), dtype=torch.long).to(device)
        
        self.n_users = len(self.df)
        self.n_items = len(self.item_cols)
        self.n_schools = len(self.school_encoder.classes_) # 始终使用编码器的类别数
        self.n_shortcuts = len(self.shortcut_cols)
        self.n_causals = len(self.causal_cols)

    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        return {
            'user_idx': self.student_idx[idx],
            'item_response': self.responses[idx],
            'causal_feat': self.feat_causal[idx],
            'shortcut_feat': self.feat_shortcut[idx],
            'school_idx': self.school_idx[idx]
        }