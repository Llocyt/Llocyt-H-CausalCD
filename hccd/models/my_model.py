import torch
import torch.nn as nn
import torch.nn.functional as F
import geoopt

class HCausalCD(nn.Module):
    def __init__(self, n_users, n_items, n_schools, n_causal, n_shortcut, emb_dim=64, c=0.5):
        super(HCausalCD, self).__init__()
        # 🔴 调整：曲率设为 0.5。
        # 0.1 太平坦（像欧氏），1.0 太弯曲（难训练）。0.5 是一个黄金折中点。
        self.c = c
        self.ball = geoopt.PoincareBall(c=c)
        self.emb_dim = emb_dim
        
        # --- [1] 实体嵌入 ---
        # std=0.01 是经验值
        self.user_emb = geoopt.ManifoldParameter(
            self.ball.random(n_users, emb_dim, std=0.01), manifold=self.ball
        )
        self.school_emb = geoopt.ManifoldParameter(
            self.ball.random(n_schools, emb_dim, std=0.01), manifold=self.ball
        )
        self.item_emb = geoopt.ManifoldParameter(
            self.ball.random(n_items, emb_dim, std=0.01), manifold=self.ball
        )
        
        # --- [2] 特征提取器 (单流，更稳) ---
        self.feature_mlp = nn.Sequential(
            nn.Linear(n_causal + n_shortcut, emb_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.3), # 增加 Dropout 防止过拟合
            nn.Linear(emb_dim * 2, emb_dim)
        )
        
        # --- [3] 预测参数 ---
        self.discrimination = nn.Parameter(torch.ones(n_items))
        self.dist_scale = nn.Parameter(torch.tensor(1.0)) 

    def forward(self, user_idx, school_idx, causal_feat, shortcut_feat, return_details=False):
        h_user = self.user_emb[user_idx]
        h_school = self.school_emb[school_idx]
        h_item = self.item_emb
        
        # --- ID Dropout ---
        if self.training and torch.rand(1).item() < 0.3:
            h_user_used = h_school
        else:
            h_user_used = h_user
            
        # ==============================================================
        # 🛡️ 核心修复：增加两道防撞护栏 (Safety Guardrails)
        # ==============================================================
        
        # 1. 这里的 c 必须取出来，防止 geoopt 内部计算错误
        # 庞加莱球半径 R = 1 / sqrt(c)
        # 我们设定一个安全半径，比边界稍微小一点点 (1e-5 -> 1e-4)
        safe_radius = (1.0 / self.c ** 0.5) - 1e-4
        
        # [护栏 1]: 保护 h_user_used
        # 如果点的模长超过安全半径，把它强行缩放回来
        norm_u = h_user_used.norm(dim=-1, keepdim=True).clamp_min(1e-15)
        cond_u = norm_u > safe_radius
        h_user_safe = torch.where(cond_u, h_user_used / norm_u * safe_radius, h_user_used)
        
        # --- 特征处理 ---
        all_features = torch.cat([causal_feat, shortcut_feat], dim=1)
        z_features = self.feature_mlp(all_features)
        
        # --- 切空间残差融合 ---
        
        # 现在对安全的点做 logmap，绝对不会爆 NaN
        z_user = self.ball.logmap0(h_user_safe)
        
        z_final = z_user + z_features
        h_final = self.ball.expmap0(z_final)
        
        # [护栏 2]: 保护 h_final (融合后的点也可能飞出去)
        norm_f = h_final.norm(dim=-1, keepdim=True).clamp_min(1e-15)
        cond_f = norm_f > safe_radius
        h_final_safe = torch.where(cond_f, h_final / norm_f * safe_radius, h_final)
        
        # --- 预测 ---
        # 使用安全的 h_final_safe 计算距离
        dists = self.ball.dist(h_final_safe.unsqueeze(1), h_item.unsqueeze(0))
        
        logits = (self.discrimination.unsqueeze(0) - dists) * self.dist_scale
        pred = torch.sigmoid(logits)
        
        if return_details:
             return pred, h_user, h_school
        return pred
    

    def get_loss(self, pred, true_response, h_user, h_school, sensitive_features):
        # 1. Masked BCE
        mask = (true_response != -1)
        valid_pred = pred[mask]
        valid_true = true_response[mask]
        
        if len(valid_true) == 0:
            loss_pred = torch.tensor(0.0, device=pred.device, requires_grad=True)
        else:
            loss_pred = F.binary_cross_entropy(valid_pred, valid_true)
        
        # 2. 层级 Loss
        loss_hier = self.ball.dist(h_user, h_school).mean()
        
        # 3. 结果均衡
        batch_size, n_items = true_response.shape
        expanded_escs = sensitive_features.unsqueeze(1).repeat(1, n_items)
        valid_escs = expanded_escs[mask]
        
        # 只有当 batch 里同时有两类人时才计算，否则 loss 波动太大
        disadv_mask = (valid_escs < -0.5)
        adv_mask = (valid_escs >= 0.5)
        
        if disadv_mask.sum() > 5 and adv_mask.sum() > 5: # 增加阈值，少于5个人不算
            mean_dis = valid_pred[disadv_mask].mean()
            mean_adv = valid_pred[adv_mask].mean()
            loss_equalize = (mean_dis - mean_adv)**2
        else:
            loss_equalize = torch.tensor(0.0).to(pred.device)

        return loss_pred, loss_hier, loss_equalize