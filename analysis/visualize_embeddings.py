import torch
import numpy as np
import matplotlib.pyplot as plt
import geoopt
import pandas as pd
from sklearn.manifold import TSNE
import os
import sys

# 动态地将项目根目录添加到 Python 路径中
# 这样我们就可以 'from hccd.dataset import ...'
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hccd.dataset import HCausalDataset
from hccd.models.my_model import HCausalCD

# ==============================================================================
# 🎯 核心配置区 (Core Configuration)
# ==============================================================================

# --- 模型和数据路径 (使用相对路径) ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COUNTRY = 'Australia'
MODEL_FILENAME = f"best_model_{COUNTRY}_auc0.8199.pth" # ⚠️ 示例文件名，请替换!
MODEL_PATH = os.path.join(PROJECT_ROOT, 'results', MODEL_FILENAME)
DATA_ROOT = os.path.join(PROJECT_ROOT, 'data', 'final_data')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'analysis', 'figures') # 所有图片都保存在这里

# --- 可视化配置 ---
NUM_STUDENTS_TO_VISUALIZE = 500
EMB_DIM = 128
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def plot_poincare_embeddings(user_embs_2d, school_embs_2d, user_school_map, title='Poincaré Ball Visualization'):
    """改进版：按学校给学生上色，突出星团结构"""
    
    fig, ax = plt.subplots(figsize=(12, 12))
    circle = plt.Circle((0, 0), 1.0, facecolor='whitesmoke', edgecolor='black', linewidth=2, zorder=0)
    ax.add_artist(circle)

    # 获取学校ID
    school_ids = list(user_school_map.keys())
    # 使用 colormap 自动生成颜色
    cmap = plt.get_cmap('viridis', len(school_ids))

    # 绘制学校中心点 (红色星星)
    ax.scatter(
        school_embs_2d[:, 0], school_embs_2d[:, 1],
        color='red', marker='*', s=250, edgecolors='black', label='School Centers', zorder=3
    )
    
    # 逐个学校绘制其学生
    for i, school_id in enumerate(school_ids):
        student_indices = user_school_map[school_id]
        ax.scatter(
            user_embs_2d[student_indices, 0],
            user_embs_2d[student_indices, 1],
            color=cmap(i),
            label=f'Students from School {school_id}',
            alpha=0.7,
            s=50,
            zorder=2
        )

    ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1)
    ax.set_aspect('equal', adjustable='box'); ax.axis('off')
    ax.set_title(title, fontsize=18)
    # ax.legend() # 学校太多，图例会爆炸，暂时注释掉

    save_path = os.path.join(OUTPUT_DIR, "poincare_school_clusters.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ School cluster visualization saved to: {save_path}")
    plt.show()


def main():
    """
    主执行函数：加载模型，提取Top-5大学校的数据，执行降维，并调用绘图函数。
    """
    print("🚀 Starting Poincaré Ball Visualization (Focusing on Top 5 Schools)...")

    # 1. 加载数据集 (用于获取元数据和映射关系)
    print(f"   Loading dataset for '{COUNTRY}' to get metadata...")
    # 注意：我们加载 'train' 或 'val' 都可以，因为我们需要的是全局的 user/school 数量和映射
    # 这里用 val_set 保持一致
    dataset = HCausalDataset(COUNTRY, 'val', root_dir=DATA_ROOT, device=DEVICE)
    
    # 2. 初始化模型并加载已训练的权重
    print(f"   Initializing model structure...")
    model = HCausalCD(
        n_users=dataset.n_users,
        n_items=dataset.n_items,
        n_schools=dataset.n_schools,
        n_causal=dataset.n_causals,
        n_shortcut=dataset.n_shortcuts,
        emb_dim=EMB_DIM
    ).to(DEVICE)
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Model file not found at '{MODEL_PATH}'")
        print("   Please check the MODEL_FILENAME in the config section of this script.")
        return

    print(f"   Loading trained weights from '{MODEL_FILENAME}'...")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    # 3. 提取所有学生和学校的嵌入向量
    print("   Extracting all embeddings from the model...")
    with torch.no_grad():
        all_user_embs = model.user_emb.cpu()
        all_school_embs = model.school_emb.cpu()

    # 4. 聚焦 Top 5 学校，筛选相关数据
    print("   Identifying Top 5 largest schools and their students...")
    # 使用 val_set.df 来找到学校 (因为 dataset 对象里有 encoder)
    school_counts = dataset.df[dataset.school_col].value_counts()
    top_5_schools_original_ids = school_counts.head(5).index.tolist()
    
    # 将学校的原始ID (如 3600001.0) 转换为模型使用的编码后ID (如 0, 1, 2...)
    # 使用 try-except 以防测试集里学校不全
    try:
        top_5_schools_encoded_ids = dataset.school_encoder.transform(top_5_schools_original_ids)
    except ValueError as e:
        print(f"⚠️ Warning: Some top schools might not be in the validation set's encoder. {e}")
        # 筛选出 encoder 中存在的学校
        valid_top_schools = [s for s in top_5_schools_original_ids if s in dataset.school_encoder.classes_]
        top_5_schools_encoded_ids = dataset.school_encoder.transform(valid_top_schools)

    # 建立一个映射：{ 编码后的学校ID: [属于该校的学生在采样批次中的索引] }
    # 同时获取这些学生在原始数据集中的索引
    user_indices_in_dataset = []
    user_school_map = {int(school_id): [] for school_id in top_5_schools_encoded_ids}
    
    current_batch_idx = 0
    for original_idx, school_id_encoded in enumerate(dataset.school_ids):
        if school_id_encoded in top_5_schools_encoded_ids:
            user_school_map[int(school_id_encoded)].append(current_batch_idx)
            user_indices_in_dataset.append(original_idx)
            current_batch_idx += 1
            
    # 根据筛选出的学生和学校索引，获取对应的嵌入向量
    sampled_user_embs = all_user_embs[user_indices_in_dataset]
    sampled_school_embs = all_school_embs[top_5_schools_encoded_ids]

    print(f"   Found {len(sampled_user_embs)} students in {len(top_5_schools_encoded_ids)} schools.")

    # 5. 降维 (保持不变的逻辑)
    if EMB_DIM > 2:
        print(f"   Reducing {EMB_DIM}D embeddings to 2D with t-SNE...")
        ball = geoopt.PoincareBall()
        
        # 将学生和学校的 embedding 拼接在一起进行降维，以保持它们的相对空间位置
        combined_embs = torch.cat([sampled_user_embs, sampled_school_embs], dim=0)
        tangent_embs = ball.logmap0(combined_embs).numpy()
        
        # t-SNE 的 perplexity 参数必须小于样本数
        perplexity_val = min(30, len(tangent_embs) - 1)
        if perplexity_val <= 0:
             print(f"❌ Error: Not enough data points ({len(tangent_embs)}) to perform t-SNE. Exiting.")
             return

        tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity_val, n_iter=1000)
        embs_2d = tsne.fit_transform(tangent_embs)
        
        # 重新缩放到单位圆盘内
        norms = np.linalg.norm(embs_2d, axis=1, keepdims=True)
        embs_2d = embs_2d / (norms.max() + 1e-5) * 0.98 # 乘以0.98防止点压线
        
        # 拆分回学生和学校
        user_embs_2d = embs_2d[:len(sampled_user_embs)]
        school_embs_2d = embs_2d[len(sampled_user_embs):]
    else: # 如果已经是2维，直接使用
        user_embs_2d = sampled_user_embs.numpy()
        school_embs_2d = sampled_school_embs.numpy()
        
    # 6. 调用绘图函数
    print("   Generating plot...")
    plot_poincare_embeddings(
        user_embs_2d, 
        school_embs_2d,
        user_school_map,
        title=f'Top 5 School Clusters in Poincaré Ball ({COUNTRY})'
    )

if __name__ == "__main__":
    main()