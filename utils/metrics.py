import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score

def calculate_tpr(y_true, y_pred):
    """计算真阳性率 (True Positive Rate)"""
    # y_true 和 y_pred 都是 0/1 数组
    actual_positives = np.sum(y_true)
    if actual_positives == 0:
        return 0.0
    true_positives = np.sum((y_pred == 1) & (y_true == 1))
    return true_positives / actual_positives

def calculate_fpr(y_true, y_pred):
    """计算假阳性率 (False Positive Rate)"""
    actual_negatives = np.sum(y_true == 0)
    if actual_negatives == 0:
        return 0.0
    false_positives = np.sum((y_pred == 1) & (y_true == 0))
    return false_positives / actual_negatives

def compute_pscrf_metrics(y_true, y_pred_prob, sensitive_attr):
    """
    计算论文表格所需的所有指标: AUC, ACC, EO, Du, IR
    
    Args:
        y_true: 真实标签 (0/1)
        y_pred_prob: 预测概率 (0.0 ~ 1.0)
        sensitive_attr: 敏感属性 (这里特指 ESCS，连续值)
        
    Returns:
        dict: 包含所有指标的字典
    """
    y_true = np.array(y_true)
    y_prob = np.array(y_pred_prob)
    y_pred = (y_prob >= 0.5).astype(int) # 二值化预测
    escs = np.array(sensitive_attr)
    
    # 1. 基础性能指标
    auc = roc_auc_score(y_true, y_prob)
    acc = accuracy_score(y_true, y_pred)
    
    # 2. 按照 ESCS 对学生进行分组 (复刻 PSCRF 逻辑)
    # 逻辑：排序后，前 25% 为弱势群体(Disadv)，后 25% 为优势群体(Adv)，中间 50% 为中间群体
    data = list(zip(escs, y_pred, y_true))
    sorted_data = sorted(data, key=lambda x: x[0]) # 按 ESCS 从低到高排序
    
    n = len(sorted_data)
    q1_index = int(n / 4)      # 25% 分位点
    q3_index = int(3 * n / 4)  # 75% 分位点
    
    # 分组数据: (escs, pred, true)
    group_disadv = sorted_data[:q1_index]        # 低 ESCS
    group_mid    = sorted_data[q1_index:q3_index] # 中 ESCS
    group_adv    = sorted_data[q3_index:]         # 高 ESCS
    
    # 辅助函数：从分组数据中提取 true 和 pred
    def get_tp(group):
        g_pred = np.array([x[1] for x in group])
        g_true = np.array([x[2] for x in group])
        return g_true, g_pred

    # 计算各组的 TPR 和 FPR
    t_dis, p_dis = get_tp(group_disadv)
    t_mid, p_mid = get_tp(group_mid)
    t_adv, p_adv = get_tp(group_adv)
    
    tpr_disadv = calculate_tpr(t_dis, p_dis)
    tpr_mid    = calculate_tpr(t_mid, p_mid)
    tpr_adv    = calculate_tpr(t_adv, p_adv)
    
    fpr_disadv = calculate_fpr(t_dis, p_dis)
    fpr_adv    = calculate_fpr(t_adv, p_adv)
    
    # 3. 计算公平性指标
    
    # --- Metric 1: EO (Equal Opportunity) ---
    # 定义：各组 TPR 的标准差 (越低越好)
    EO = np.std([tpr_disadv, tpr_mid, tpr_adv])
    
    # --- Metric 2: Du (Difference in Underestimation) ---
    # 定义：FNR (False Negative Rate) 的差异
    # FNR = 1 - TPR
    fnr_disadv = 1 - tpr_disadv
    fnr_adv = 1 - tpr_adv
    Du = fnr_disadv - fnr_adv  # 弱势群体的漏报率 - 优势群体的漏报率 (通常弱势群体更容易被低估)
    
    # --- Metric 3: IR (Impact Ratio / Implicit Ratio) ---
    # PSCRF 里的特殊定义，结合了 Precision 和 Recall
    beta = 2
    # 防止分母为 0
    prec_denom = tpr_disadv + fpr_disadv
    precision = tpr_disadv / prec_denom if prec_denom != 0 else 0
    
    rec_denom = tpr_disadv + fnr_disadv # 其实就是 tpr + (1-tpr) = 1, 除非没有正样本
    recall = tpr_disadv / rec_denom if rec_denom != 0 else 0
    
    # F-beta score 变体?
    ir_denom = (beta**2 * precision + recall)
    if ir_denom == 0:
        IR = 0
    else:
        IR = (1 + beta**2) * (precision * recall) / ir_denom
        
    return {
        'AUC': auc,
        'ACC': acc,
        'EO': EO,
        'Du': Du,       # 表格中的 D_under_disadv
        'IR': IR
    }