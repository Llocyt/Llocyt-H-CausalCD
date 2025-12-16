import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 配置
DATA_PATH = "./data/processed/pisa2015_aus_bra.csv"
OUTPUT_DIR = "./analysis/figures"
COUNTRIES = ['AUS', 'BRA']

def plot_motivation():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    print(f"Loading data from {DATA_PATH}...")
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        print(f"❌ Error: 文件未找到: {DATA_PATH}")
        return

    # --- 检查关键列是否存在 ---
    if 'shortcut_escs' not in df.columns:
        # 尝试自动修正常见命名，或者报错
        if 'ESCS' in df.columns:
            print("Warning: 未找到 'shortcut_escs'，使用 'ESCS' 代替")
            df.rename(columns={'ESCS': 'shortcut_escs'}, inplace=True)
        else:
            print("❌ Error: 数据集中缺少 ESCS 相关列")
            return

    # 1. 计算每个学生的平均分 (Score)
    item_cols = [c for c in df.columns if c.startswith('CM') and c.endswith('S')]
    
    if not item_cols:
        print("❌ Error: 未找到符合 'CM...S' 格式的题目列")
        return

    print(f"Found {len(item_cols)} item columns.")
    
    # 确保是数值类型 (防止读入为 object 导致计算错误)
    temp_df = df[item_cols].apply(pd.to_numeric, errors='coerce')
    
    # 计算逻辑：将 -1 (跳过/未达) 视为 NaN，计算 mean
    # 注意：如果某学生全是 -1，mean 结果为 NaN，后面 groupby 时会自动忽略
    df['avg_score'] = temp_df.replace(-1, np.nan).mean(axis=1)
    
    # 2. 设置绘图风格
    sns.set(style="whitegrid", font_scale=1.1) #稍微调小字体防止遮挡
    fig, axes = plt.subplots(1, 2, figsize=(15, 6)) # 稍微加宽
    
    # --- 子图 (a): 个人层面的偏差 ---
    print("Plotting Student-level Bias...")
    plot_data = []
    
    for cnt in COUNTRIES:
        sub_df = df[df['CNT'] == cnt].copy()
        
        # 移除 ESCS 为空的数据，防止 quantile 报错
        sub_df = sub_df.dropna(subset=['shortcut_escs', 'avg_score'])
        
        if sub_df.empty:
            continue

        q1 = sub_df['shortcut_escs'].quantile(0.25)
        q3 = sub_df['shortcut_escs'].quantile(0.75)
        
        low_group = sub_df[sub_df['shortcut_escs'] <= q1]['avg_score'].mean()
        high_group = sub_df[sub_df['shortcut_escs'] >= q3]['avg_score'].mean()
        
        plot_data.append({'Country': cnt, 'Group': 'Disadvantaged\n(Bottom 25%)', 'Score': low_group})
        plot_data.append({'Country': cnt, 'Group': 'Advantaged\n(Top 25%)', 'Score': high_group})
    
    if plot_data:
        pdf = pd.DataFrame(plot_data)
        sns.barplot(x='Country', y='Score', hue='Group', data=pdf, ax=axes[0], palette=['#ff9999', '#99ccff'])
        axes[0].set_title('(a) Performance Gap by SES', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Avg. Correctness Rate')
        axes[0].set_ylim(0, 1.0) # 修正：正确率通常最高是 1.0 不是 0.8
        axes[0].legend(title=None, loc='upper center') # 调整图例位置
    else:
        axes[0].text(0.5, 0.5, "No Data Available", ha='center')

    # --- 子图 (b): 学校层面的偏差 ---
    print("Plotting School-level Bias...")
    
    # 聚合前移除空值
    valid_school_data = df.dropna(subset=['shortcut_escs', 'avg_score'])
    
    school_group = valid_school_data.groupby(['CNT', 'CNTSCHID']).agg({
        'shortcut_escs': 'mean',
        'avg_score': 'mean'
    }).reset_index()
    
    sns.scatterplot(x='shortcut_escs', y='avg_score', hue='CNT', data=school_group, 
                    ax=axes[1], alpha=0.5, palette={'AUS': 'blue', 'BRA': 'green'}, s=30) # s=30 调整点大小
    
    # 画回归线
    for color, cnt in zip(['blue', 'green'], COUNTRIES):
        subset = school_group[school_group['CNT']==cnt]
        if not subset.empty:
            sns.regplot(x='shortcut_escs', y='avg_score', data=subset, 
                        ax=axes[1], scatter=False, color=color, 
                        line_kws={'linestyle':'--', 'linewidth': 2})

    axes[1].set_title('(b) School SES vs. Performance', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('School Average ESCS')
    axes[1].set_ylabel('School Average Score')
    
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "motivation_analysis.png")
    plt.savefig(save_path, dpi=300)
    print(f"✅ Figure saved to: {save_path}")
    plt.show()

if __name__ == "__main__":
    plot_motivation()