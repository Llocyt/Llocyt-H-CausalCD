import pandas as pd
import numpy as np
import os
import json
import pickle
from tqdm import tqdm

# 🔴 修改输入输出路径
INPUT_FILE = "./data/processed_full/pisa2015_full.csv"
META_FILE = "./data/processed_full/metadata.pkl"
OUTPUT_ROOT = "./data/final_data_full" 

TRAIN_RATIO = 0.8 
COUNTRY_MAP = {'AUS': 'Australia', 'BRA': 'Brazil'}

def split_full_entries():
    print(f"🚀 Splitting FULL Dataset (Entry-Level)...")
    
    if not os.path.exists(INPUT_FILE):
        print("❌ Run build_full_pisa_dataset.py first!")
        return

    df = pd.read_csv(INPUT_FILE)
    with open(META_FILE, 'rb') as f:
        meta = pickle.load(f)
    item_cols = meta['item_cols']
    
    dataset_info = {
        "description": "H-CausalCD Full Dataset (Aligned with PSCRF Scale)",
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

    if not os.path.exists(OUTPUT_ROOT): os.makedirs(OUTPUT_ROOT)

    for country_code, folder_name in COUNTRY_MAP.items():
        print(f"\nProcessing {folder_name} ({country_code})...")
        df_country = df[df['CNT'] == country_code].copy().reset_index(drop=True)
        
        # --- Masking 逻辑 (同之前) ---
        train_df = df_country.copy()
        test_df = df_country.copy()
        X = df_country[item_cols].values
        train_matrix = X.copy()
        test_matrix = np.full(X.shape, -1.0)
        
        print("   Masking entries...")
        for r in tqdm(range(len(X))):
            valid_idx = np.where(X[r] != -1)[0]
            if len(valid_idx) < 2: continue
            np.random.shuffle(valid_idx)
            split = int(len(valid_idx) * TRAIN_RATIO)
            test_idx = valid_idx[split:]
            
            train_matrix[r, test_idx] = -1.0
            test_matrix[r, test_idx] = X[r, test_idx]

        train_df[item_cols] = train_matrix
        test_df[item_cols] = test_matrix
        
        save_dir = os.path.join(OUTPUT_ROOT, folder_name)
        if not os.path.exists(save_dir): os.makedirs(save_dir)
        train_df.to_csv(os.path.join(save_dir, 'train.csv'), index=False)
        test_df.to_csv(os.path.join(save_dir, 'val.csv'), index=False)
        test_df.to_csv(os.path.join(save_dir, 'test.csv'), index=False)
        
        dataset_info["countries"][folder_name] = {"n_users": len(train_df)}
        print(f"   Saved {folder_name}: {len(train_df)} users")

    with open(os.path.join(OUTPUT_ROOT, "dataset_info.json"), 'w') as f:
        json.dump(dataset_info, f, indent=4)
        
    # 创建辅助文件
    open(os.path.join(OUTPUT_ROOT, "__init__.py"), 'a').close()
    with open(os.path.join(OUTPUT_ROOT, "utils.py"), "w") as f:
        f.write("import json\ndef load_info(path='./data/final_data_full/dataset_info.json'):\n    with open(path, 'r') as f:\n        return json.load(f)\n")

if __name__ == "__main__":
    split_full_entries()