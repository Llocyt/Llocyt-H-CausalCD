import pandas as pd
import numpy as np
import os
import json
import pickle
from tqdm import tqdm

# ==============================================================================
# 🎯 核心配置区 (Core Configuration)
# ==============================================================================
# 输入：我们最初生成的、包含所有学生的 pisa2015_aus_bra.csv
INPUT_FILE = "./data/processed/pisa2015_aus_bra.csv"
META_FILE = "./data/processed/metadata.pkl"

# 🔴 输出：一个新的文件夹，以区分未经过滤的数据
OUTPUT_ROOT = "./data/final_data_filtered" 

# --- 过滤配置 ---
MIN_RECORDS = 10  # 和 PSCRF 论文保持一致：过滤掉作答记录少于10条的学生

# --- 切分配置 ---
TRAIN_RATIO = 0.8  # 80% 的交互记录用于训练，20% 用于测试

COUNTRY_MAP = {'AUS': 'Australia', 'BRA': 'Brazil'}

# --- 变量释义 (用于 dataset_info.json) ---
VARIABLE_DESCRIPTIONS = {
    "CNT": "Country Code (AUS/BRA)",
    "CNTSCHID": "School ID (Intl. PISA ID)",
    "CNTSTUID": "Student ID (Intl. PISA ID)",
    "shortcut_escs": "Index of Economic, Social and Cultural Status",
    "shortcut_gender": "Student Gender (1=Female, 2=Male)",
    "shortcut_parent_edu": "Parents' Highest Education Level (HISCED)",
    "shortcut_immig": "Immigration Status",
    "shortcut_lang": "Language Spoken at Home",
    "shortcut_anxiety": "Personality: Test Anxiety Index",
    "causal_books": "Number of Books at Home",
    "causal_ict_res": "ICT Resources Availability Index",
    "causal_study_time": "Total Learning Time per Week (Minutes)",
    "causal_motivation": "Achievement Motivation Index",
    "causal_belonging": "Sense of Belonging to School Index",
    "item_description": "Math Items (-1: Mask/Missing, 0: Incorrect, 1: Correct)"
}

def split_entries_with_filter():
    print(f"🚀 Starting Entry-Level Split with Filtering (min_records={MIN_RECORDS})...")
    
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Error: Input file not found: {INPUT_FILE}")
        print("   Please run 'build_hccd_dataset.py' with masking logic first.")
        return

    df = pd.read_csv(INPUT_FILE)
    with open(META_FILE, 'rb') as f:
        meta = pickle.load(f)
    item_cols = meta['item_cols']
    
    if not os.path.exists(OUTPUT_ROOT):
        os.makedirs(OUTPUT_ROOT)
        print(f"   Created new output directory: {OUTPUT_ROOT}")

    # 构建 dataset_info.json 结构
    dataset_info = {
        "description": f"H-CausalCD Dataset (Entry-Level Split, Filtered with min_records={MIN_RECORDS})",
        "n_items": len(item_cols),
        "col_names": {
            "items": item_cols,
            "shortcuts": meta['shortcut_cols'],
            "causals": meta['causal_cols'],
            "school_id": "CNTSCHID",
            "student_id": "CNTSTUID"
        },
        "variable_meanings": VARIABLE_DESCRIPTIONS,
        "countries": {}
    }

    for country_code, folder_name in COUNTRY_MAP.items():
        print(f"\nProcessing {folder_name} ({country_code})...")
        
        df_country = df[df['CNT'] == country_code].copy()
        
        # --- 🔴 核心修改：过滤学生 ---
        print(f"   Original student count: {len(df_country)}")
        valid_counts = (df_country[item_cols] != -1).sum(axis=1)
        filtered_df_country = df_country[valid_counts >= MIN_RECORDS].copy().reset_index(drop=True)
        print(f"   Filtered student count: {len(filtered_df_country)} (Removed {len(df_country) - len(filtered_df_country)} students)")
        # --- 过滤结束 ---

        train_df = filtered_df_country.copy()
        test_df = filtered_df_country.copy()
        
        X = filtered_df_country[item_cols].values
        train_matrix = X.copy()
        test_matrix = np.full(X.shape, -1.0)
        
        print("   Masking entries randomly (80% Train / 20% Test)...")
        rows, _ = X.shape
        for r in tqdm(range(rows)):
            valid_indices = np.where(X[r] != -1)[0]
            if len(valid_indices) < 2: 
                continue
            np.random.shuffle(valid_indices)
            split_point = int(len(valid_indices) * TRAIN_RATIO)
            if split_point == len(valid_indices): # 确保测试集至少有一个样本
                split_point -= 1
            
            test_idx = valid_indices[split_point:]
            train_matrix[r, test_idx] = -1.0
            test_matrix[r, test_idx] = X[r, test_idx]

        train_df[item_cols] = train_matrix
        test_df[item_cols] = test_matrix
        
        save_dir = os.path.join(OUTPUT_ROOT, folder_name)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
            
        train_df.to_csv(os.path.join(save_dir, 'train.csv'), index=False)
        test_df.to_csv(os.path.join(save_dir, 'val.csv'), index=False)
        test_df.to_csv(os.path.join(save_dir, 'test.csv'), index=False)
        
        dataset_info["countries"][folder_name] = {
            "n_users": len(train_df),
            "split_type": "Entry-Level (Random Masking 80/20)",
            "filtering": f"min_records >= {MIN_RECORDS}"
        }
        print(f"   Saved {folder_name}: {len(train_df)} rows")

    # 保存 JSON 和辅助文件
    with open(os.path.join(OUTPUT_ROOT, "dataset_info.json"), 'w') as f:
        json.dump(dataset_info, f, indent=4)
    
    open(os.path.join(OUTPUT_ROOT, "__init__.py"), 'a').close()
    utils_path = os.path.join(OUTPUT_ROOT, "utils.py")
    if not os.path.exists(utils_path):
        with open(utils_path, "w") as f:
            f.write("import json\ndef load_info(path='./data/final_data_filtered/dataset_info.json'):\n    with open(path, 'r') as f:\n        return json.load(f)\n")

    print(f"\n✅ Filtered dataset successfully generated in: '{OUTPUT_ROOT}'")

if __name__ == "__main__":
    split_entries_with_filter()