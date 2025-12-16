import pandas as pd
import numpy as np

# 你的数据路径
FILE_PATH = "./data/final_data_filtered/Australia/train.csv"

def check_data():
    print(f"🧐 Checking data: {FILE_PATH}")
    df = pd.read_csv(FILE_PATH)
    
    # 1. 检查题目 (Items)
    item_cols = [c for c in df.columns if c.startswith('CM') and c.endswith('S')]
    responses = df[item_cols].values
    
    print(f"\n--- 1. Item Statistics ---")
    print(f"Total Items: {len(item_cols)}")
    print(f"Value Counts (Global):")
    unique, counts = np.unique(responses, return_counts=True)
    total = responses.size
    for u, c in zip(unique, counts):
        print(f"  Value {u}: {c} ({c/total*100:.2f}%)")
    
    # 警告：如果 -1 超过 95%，说明数据太稀疏，模型很难学
    # 警告：如果 0 和 1 极度不平衡（比如 1 只有 1%），需要更强的加权

    # 2. 检查特征 (Features)
    feat_cols = [c for c in df.columns if c.startswith('shortcut_') or c.startswith('causal_')]
    print(f"\n--- 2. Feature Statistics ---")
    print(df[feat_cols].describe().loc[['mean', 'std', 'min', 'max']])
    
    # 警告：如果 mean 离 0 很远，或者 std 离 1 很远，说明归一化失效
    # 警告：如果 min/max 有异常大数（如 9999），说明有脏数据

    # 3. 检查学校 (Schools)
    print(f"\n--- 3. Hierarchy Statistics ---")
    n_students = len(df)
    n_schools = df['CNTSCHID'].nunique()
    print(f"Num Students: {n_students}")
    print(f"Num Schools:  {n_schools}")
    print(f"Avg Students per School: {n_students / n_schools:.2f}")
    
    # 警告：如果平均每个学校只有 1-2 个学生，层级聚类（School Embedding）将失效！

if __name__ == "__main__":
    check_data()