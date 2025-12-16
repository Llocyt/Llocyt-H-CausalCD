# utils/loss.py
import torch
import torch.nn.functional as F

def consistency_loss(pred_original, pred_shuffled):
    """
    H-CausalCD 的核心去噪 Loss
    目标：即使 Shortcut 特征被随机打乱，模型的预测结果也不应发生巨大变化。
    这意味着模型主要依赖 Causal 特征和 User Embedding，而非 Shortcut。
    """
    # 使用 MSE 或 KL Divergence 强迫两个分布一致
    return F.mse_loss(pred_original, pred_shuffled)