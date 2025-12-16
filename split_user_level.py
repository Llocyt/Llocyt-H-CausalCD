import pandas as pd
import numpy as np
import os
import json
import pickle

# ================= 配置 =================
# 输入全量数据
INPUT_FILE = "./data/processed_full/pisa2015_full.csv"
META_FILE = "./data/processed_full/metadata.pkl"
# 🔴 输出到新文件夹，以免混淆
OUTPUT_ROOT = "./data/final_data_user_split" 

TRAIN_RATIO = 0.8 
MIN_RECORDS = 10
COUNTRY_MAP = {'AUS': 'Australia', 'BRA': 'Brazil'}

def split_users():
    print(f"🚀 Starting User-Level Split (Cold Start Scenario)...")
    
    if not os.path.exists(INPUT_FILE): return

    df = pd.read_csv(INPUT_FILE)
    with open(META_FILE, 'rb') as f: meta = pickle.load(f)
    item_cols = meta['item_cols']
    
    if not os.path.exists(OUTPUT_ROOT): os.makedirs(OUTPUT_ROOT)

    # 准备 dataset_info
    dataset_info = {
        "description": "H-CausalCD Dataset (User-Level Split for Cold Start)",
        "n_items": len(item_cols),
        "col_names": {
            "items": item_cols,
            "shortcuts": meta['shortcut_cols'],
            "causals": meta['causal_cols'],
            "school_id": "CNTSCHID",
            "student_id": "CNTSTUID"
        },
        "countries": {}
    }

    for country_code, folder_name in COUNTRY_MAP.items():
        print(f"\nProcessing {folder_name} ({country_code})...")
        
        # 1. 筛选该国数据 & 过滤少于10条记录的学生
        df_country = df[df['CNT'] == country_code].copy()
        valid_counts = (df_country[item_cols] != -1).sum(axis=1)
        df_country = df_country[valid_counts >= MIN_RECORDS].reset_index(drop=True)
        
        # 2. 获取所有唯一的学生 ID
        unique_students = df_country['CNTSTUID'].unique()
        np.random.shuffle(unique_students)
        
        # 3. 按学生切分 ID
        n_students = len(unique_students)
        n_train = int(n_students * TRAIN_RATIO)
        
        train_ids = set(unique_students[:n_train])
        test_ids = set(unique_students[n_train:])
        
        # 4. 根据 ID 切分 DataFrame
        # 训练集：只包含 train_ids 的学生
        train_df = df_country[df_country['CNTSTUID'].isin(train_ids)].copy()
        
        # 测试集：只包含 test_ids 的学生
        test_df = df_country[df_country['CNTSTUID'].isin(test_ids)].copy()
        
        # 注意：在 User-level Split 中，不需要 Masking 矩阵内部
        # 因为测试集的学生在训练集里完全没出现过，本身就是全盲的
        
        save_dir = os.path.join(OUTPUT_ROOT, folder_name)
        if not os.path.exists(save_dir): os.makedirs(save_dir)
            
        train_df.to_csv(os.path.join(save_dir, 'train.csv'), index=False)
        test_df.to_csv(os.path.join(save_dir, 'val.csv'), index=False) # Val = Test
        test_df.to_csv(os.path.join(save_dir, 'test.csv'), index=False)
        
        print(f"   Total Students: {n_students}")
        print(f"   Train Students: {len(train_df)} | Test Students: {len(test_df)}")
        
        dataset_info["countries"][folder_name] = {
            "n_train_users": len(train_df),
            "n_test_users": len(test_df),
            "split_type": "User-Level (Cold Start)"
        }

    with open(os.path.join(OUTPUT_ROOT, "dataset_info.json"), 'w') as f:
        json.dump(dataset_info, f, indent=4)
        
    open(os.path.join(OUTPUT_ROOT, "__init__.py"), 'a').close()
    with open(os.path.join(OUTPUT_ROOT, "utils.py"), "w") as f:
        f.write("import json\ndef load_info(path='./data/final_data_user_split/dataset_info.json'):\n    with open(path, 'r') as f:\n        return json.load(f)\n")

if __name__ == "__main__":
    split_users()