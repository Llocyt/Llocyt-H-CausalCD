import torch
from torch.utils.data import DataLoader
import geoopt
from tqdm import tqdm
import os
import math

from hccd.dataset import HCausalDataset
from hccd.models.my_model import HCausalCD
from utils.loss import consistency_loss
from utils.metrics import compute_pscrf_metrics

SAVE_DIR = "/home/home2/llocyt/code/CD/H-CausalCD-Project/results"
COUNTRY = 'Australia'
torch.set_default_dtype(torch.float64)
# --- 🔴 黄金配置 ---
BATCH_SIZE = 256    # 大 Batch 极重要，让 loss_eq 计算更准
EPOCHS = 150
LR = 0.005            # 初始大学习率，冲 AUC
LR_MIN = 0.001       # 最小学习率

# --- 权重 ---
LAMBDA_HIER = 1.0
LAMBDA_CONS = 5.0   # 回归温和
LAMBDA_EQUAL = 2.0   # 回归温和

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def main():
    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR)

    print(f"🚀 Running Stable H-CausalCD on {COUNTRY}...")

    # DATA_ROOT = './data/final_data_user_split'
    DATA_ROOT = './data/final_data_full'
    print("   Loading Train Set...")
    train_set = HCausalDataset(COUNTRY, 'train', root_dir=DATA_ROOT, device=DEVICE)
    
    print("   Loading Val Set (Syncing Encoder)...")
    # 🔴 将训练集的 encoder 传给验证集
    val_set = HCausalDataset(COUNTRY, 'val', root_dir=DATA_ROOT, device=DEVICE, school_encoder=train_set.school_encoder)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
    
    model = HCausalCD(
        n_users=train_set.n_users, n_items=train_set.n_items, n_schools=train_set.n_schools,
        n_causal=train_set.n_causals, n_shortcut=train_set.n_shortcuts, 
        emb_dim=256, # 🔴 保持 64
        c=0.5       # 🔴 调整曲率为 0.5
    ).to(DEVICE)
    
    optimizer = geoopt.optim.RiemannianAdam(model.parameters(), lr=LR)
    
    # 学习率衰减策略：Cosine 退火
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR_MIN)
    
    best_auc = 0.0
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1} LR={optimizer.param_groups[0]['lr']:.4f}")
        
        for batch in pbar:
            u_idx, s_idx, resp, feat_c, feat_s = (
                batch['user_idx'], batch['school_idx'], batch['item_response'],
                batch['causal_feat'], batch['shortcut_feat']
            )
            
            optimizer.zero_grad()
            
            # Forward 1
            pred, h_u, h_sch = model(u_idx, s_idx, feat_c, feat_s, return_details=True)
            loss_p, loss_h, loss_eq = model.get_loss(pred, resp, h_u, h_sch, feat_s[:, 0])
            
            # Forward 2 (Shuffle)
            shuffled_idx = torch.randperm(feat_s.size(0))
            feat_s_shuffled = feat_s[shuffled_idx]
            pred_cf = model(u_idx, s_idx, feat_c, feat_s_shuffled)
            
            loss_c = consistency_loss(pred, pred_cf)
            
            # 动态权重: 前 20 轮不加公平性，让 AUC 先飞
            if epoch < 20:
                w_cons, w_eq = 0.0, 0.0
            else:
                w_cons, w_eq = LAMBDA_CONS, LAMBDA_EQUAL
            
            loss = loss_p + LAMBDA_HIER * loss_h + w_cons * loss_c + w_eq * loss_eq
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
        
        scheduler.step()

        # --- Validation ---
        res = evaluate(model, val_loader)
        
        # 🔴 修复了打印，加上了 Du
        print(f"\nResults:")
        print(f"   AUC: {res['AUC']:.4f} | ACC: {res['ACC']:.4f}")
        print(f"   EO : {res['EO']:.4f} | Du : {res['Du']:.4f} | IR : {res['IR']:.4f}")

        if res['AUC'] > best_auc:
            best_auc = res['AUC']
            save_path = os.path.join(SAVE_DIR, f"best_model_auc{best_auc:.4f}.pth")
            torch.save(model.state_dict(), save_path)
            print(f"💾 Best Saved: {save_path}")

def evaluate(model, loader):
    model.eval()
    preds_prob = []
    trues = []
    escs_list = []
    with torch.no_grad():
        for batch in loader:
            batch_escs = batch['shortcut_feat'][:, 0]
            pred = model(
                batch['user_idx'], batch['school_idx'], 
                batch['causal_feat'], batch['shortcut_feat']
            )
            raw_responses = batch['item_response']
            mask = (raw_responses != -1)
            if not torch.any(mask): continue
            
            valid_pred = pred[mask]
            valid_true = raw_responses[mask]
            expanded_escs = batch_escs.unsqueeze(1).repeat(1, raw_responses.shape[1])
            valid_escs = expanded_escs[mask]
            
            preds_prob.extend(valid_pred.cpu().numpy())
            trues.extend(valid_true.cpu().numpy())
            escs_list.extend(valid_escs.cpu().numpy())

    if len(trues) == 0: return {'AUC': 0, 'ACC': 0, 'EO': 0, 'Du': 0, 'IR': 0}
    return compute_pscrf_metrics(trues, preds_prob, escs_list)

if __name__ == "__main__":
    main()