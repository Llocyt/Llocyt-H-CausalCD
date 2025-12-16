import pandas as pd
import numpy as np
import os
import pickle

# ================= 配置区 =================
RAW_DIR = "./data/raw"
OUT_DIR = "./data/processed_full" # 🔴 新的输出目录
COG_FILE = "cy6_ms_cmb_stu_cog.sas7bdat"
QQQ_FILE = "cy6_ms_cmb_stu_qqq.sas7bdat"

TARGET_COUNTRIES = ['AUS', 'BRA']
MIN_RECORDS = 10  # 🔴 对齐 PSCRF：最少做 10 道题

# 变量映射 (保持不变)
SHORTCUT_MAP = {
    'ESCS': 'shortcut_escs', 'ST004D01T': 'shortcut_gender',
    'HISCED': 'shortcut_parent_edu', 'IMMIG': 'shortcut_immig',
    'ST022Q01TA': 'shortcut_lang', 'ANXTEST': 'shortcut_anxiety'
}
CAUSAL_MAP = {
    'ST013Q01TA': 'causal_books', 'ICTRES': 'causal_ict_res',
    'TMINS': 'causal_study_time', 'MOTIVAT': 'causal_motivation',
    'BELONG': 'causal_belonging'
}
ID_COLS = ['CNT', 'CNTSCHID', 'CNTSTUID']

def safe_decode(x):
    if isinstance(x, bytes): return x.decode('utf-8')
    return x

def process_full_data():
    if not os.path.exists(OUT_DIR): os.makedirs(OUT_DIR)
    print(f"🚀 开始构建全量数据集 (Target: ~180+ Items)...")

    # 1. 读取 QQQ (问卷)
    print(f"📖 Reading QQQ...")
    qqq_path = os.path.join(RAW_DIR, QQQ_FILE)
    df_qqq = pd.read_sas(qqq_path, format='sas7bdat', encoding='latin-1')
    df_qqq['CNT'] = df_qqq['CNT'].apply(safe_decode)
    df_qqq = df_qqq[df_qqq['CNT'].isin(TARGET_COUNTRIES)].copy()
    
    req_cols = ID_COLS + list(SHORTCUT_MAP.keys()) + list(CAUSAL_MAP.keys())
    df_qqq = df_qqq[[c for c in req_cols if c in df_qqq.columns]]
    df_qqq = df_qqq.rename(columns={**SHORTCUT_MAP, **CAUSAL_MAP})
    
    # 填充缺失值
    for col in df_qqq.columns:
        if col not in ID_COLS:
            df_qqq[col] = df_qqq[col].fillna(df_qqq[col].mean())

    # 2. 读取 COG (题目) - 🔴 关键修改：扩大搜索范围
    print(f"🧠 Reading COG (Full Scan)...")
    cog_path = os.path.join(RAW_DIR, COG_FILE)
    df_cog = pd.read_sas(cog_path, format='sas7bdat', encoding='latin-1')
    df_cog['CNT'] = df_cog['CNT'].apply(safe_decode)
    df_cog = df_cog[df_cog['CNT'].isin(TARGET_COUNTRIES)].copy()

    # 自动寻找所有可能的题目列
    # PISA 2015 题目特征：以 C, D, P, M, R, S 开头，通常包含数字
    # 并且我们只想要 Scored Items (通常值是 0, 1, 7, 8, 9)
    potential_items = []
    for col in df_cog.columns:
        if col in ID_COLS: continue
        # 排除 PV (Plausible Values) 和 W_ (权重)
        if col.startswith('PV') or col.startswith('W_') or col.startswith('VER'): continue
        
        # 简单启发式：如果这一列包含 0 和 1，且没有奇怪的大数，就算题目
        # 且为了对齐 PSCRF，我们主要找 Math/Science/Reading 的原始分
        if any(prefix in col for prefix in ['CM', 'DM', 'DR', 'DS', 'PS', 'CS']):
             potential_items.append(col)

    print(f"   初步扫描到 {len(potential_items)} 个潜在题目列...")
    
    # 3. 智能二值化与过滤
    print("⚖️ Binarizing & Filtering Items...")
    
    valid_item_cols = []
    
    def binarize(x):
        if pd.isna(x): return -1.0
        if x > 0 and x < 7: return 1.0 # 对
        if x == 0: return 0.0          # 错
        return -1.0                    # 缺失
    
    # 对每一列进行处理
    for col in potential_items:
        # 转换
        df_cog[col] = df_cog[col].apply(binarize)
        
        # 检查有效性：如果这一列全是 -1，说明这个国家没考这道题，扔掉
        if (df_cog[col] != -1).sum() > 0:
            valid_item_cols.append(col)

    print(f"   最终保留有效题目数: {len(valid_item_cols)} (Should be close to 180)")
    
    df_cog = df_cog[ID_COLS + valid_item_cols]

    # 4. 合并
    print("🔗 Merging...")
    full_df = pd.merge(df_cog, df_qqq, on=ID_COLS, how='inner')
    
    # 5. 🔴 对齐 PSCRF 的过滤策略
    print(f"🧹 Filtering students with < {MIN_RECORDS} responses...")
    n_before = len(full_df)
    
    # 计算有效答题数 (不等于 -1)
    response_counts = (full_df[valid_item_cols] != -1).sum(axis=1)
    full_df = full_df[response_counts >= MIN_RECORDS]
    
    n_after = len(full_df)
    print(f"   Removed {n_before - n_after} students. Remaining: {n_after}")

    # 6. 保存
    out_csv = os.path.join(OUT_DIR, 'pisa2015_full.csv')
    full_df.to_csv(out_csv, index=False)
    
    metadata = {
        'n_users': len(full_df),
        'n_items': len(valid_item_cols),
        'n_schools': full_df['CNTSCHID'].nunique(),
        'item_cols': valid_item_cols,
        'shortcut_cols': list(SHORTCUT_MAP.values()),
        'causal_cols': list(CAUSAL_MAP.values()),
        'school_col': 'CNTSCHID',
        'country_col': 'CNT'
    }
    with open(os.path.join(OUT_DIR, 'metadata.pkl'), 'wb') as f:
        pickle.dump(metadata, f)
        
    print(f"✅ 全量数据构建完成！保存至 {OUT_DIR}")

if __name__ == "__main__":
    process_full_data()