import pandas as pd
import numpy as np
import ast
from collections import Counter

# ================= 配置 =================
# 请修改为你服务器上 PSCRF 数据集 train.csv 的实际路径
# 例如: /home/home2/llocyt/code/CD/PSCRF-main/data/Australia/train.csv
FILE_PATH = "/home/home2/llocyt/code/CD/PSCRF-main/datasets/Australia/train.csv" 

def analyze_pscrf_structure():
    if not os.path.exists(FILE_PATH):
        print(f"❌ 错误: 找不到文件 {FILE_PATH}")
        return

    print(f"🚀 正在分析 PSCRF 数据: {FILE_PATH} ...")
    df = pd.read_csv(FILE_PATH)
    
    # --- 1. 基础概览 ---
    print(f"\n[1] 数据形状与样本")
    print(f"    行数 (Interactions): {len(df)}")
    print(f"    列名: {list(df.columns)}")
    print(f"    前3行示例:\n{df[['CNTSTUID', 'exercise_id', 'score', 'knowledge_list']].head(3)}")

    # --- 2. 核心侦探：Knowledge List 是什么？ ---
    print(f"\n[2] 🕵️‍♂️ 深度侦查 'knowledge_list'")
    
    # 尝试解析字符串列表，例如 "[1, 2]" -> [1, 2]
    try:
        # 假设它是字符串格式的列表
        if isinstance(df['knowledge_list'].iloc[0], str):
            df['parsed_kc'] = df['knowledge_list'].apply(ast.literal_eval)
        else:
            df['parsed_kc'] = df['knowledge_list']
            
        # 2.1 统计知识点总数
        all_kcs = [kc for sublist in df['parsed_kc'] for kc in sublist]
        unique_kcs = sorted(list(set(all_kcs)))
        print(f"    总共有多少个不同的知识点 ID? {len(unique_kcs)}")
        print(f"    知识点 ID 列表: {unique_kcs}")
        
        # 2.2 验证 Q-Matrix 属性：同一个 exercise_id 是否对应固定的 knowledge_list？
        # 如果是，说明这是静态映射；如果不是，说明是动态的
        consistency = df.groupby('exercise_id')['knowledge_list'].nunique()
        if consistency.max() == 1:
            print("    ✅ 结论：题目与知识点是【静态绑定】的 (Static Q-Matrix)。")
            print("       这意味着作者预先定义好了每道题考什么，然后 Join 进来的。")
        else:
            print("    ⚠️ 结论：题目与知识点是【动态】的 (同一道题对不同人有不同知识点？)。这很罕见。")
            
        # 2.3 每道题平均考查多少个知识点？
        kc_lengths = df['parsed_kc'].apply(len)
        print(f"    平均每题包含知识点数: {kc_lengths.mean():.2f}")
        print(f"    最多的一题包含: {kc_lengths.max()} 个")

    except Exception as e:
        print(f"    解析失败 (可能不是列表格式): {e}")
        print(f"    原始样本: {df['knowledge_list'].iloc[0]}")

    # --- 3. 题目与分数 ---
    print(f"\n[3] 题目与分数分布")
    n_items = df['exercise_id'].nunique()
    print(f"    题目总数 (Item Count): {n_items}")
    print(f"    分数分布 (Score):")
    print(df['score'].value_counts(normalize=True))
    # 检查是否有 -1
    if -1 in df['score'].values:
        print("    ⚠️ 注意：数据包含 -1 (Masking/Missing)！")
    else:
        print("    ℹ️ 注意：数据不包含 -1。要么是全做完了，要么是没做的被填充为0了。")

    # --- 4. 敏感属性与背景 ---
    print(f"\n[4] 敏感属性 (ESCS & FISCED)")
    print(f"    ESCS (家庭地位) - Mean: {df['ESCS'].mean():.4f}, Min: {df['ESCS'].min():.2f}, Max: {df['ESCS'].max():.2f}")
    print(f"    FISCED (父亲学历) - 分布:\n{df['FISCED'].value_counts().sort_index()}")

    # --- 5. 学生重合度 (Sparsity) ---
    print(f"\n[5] 数据稀疏度")
    n_students = df['CNTSTUID'].nunique()
    avg_logs = len(df) / n_students
    print(f"    学生总数: {n_students}")
    print(f"    平均每人做题数: {avg_logs:.2f}")
    print(f"    矩阵填充率: {avg_logs / n_items * 100:.2f}%")

if __name__ == "__main__":
    import os
    analyze_pscrf_structure()