# AlphaFree – Steam Dataset 2025

## 1. 目錄結構

```text
AlphaFree/
├── main.py
├── prepare_steam2025.py
├── requirements.txt
├── configs/
│   └── steam2025.yaml
├── models/
└── data/
    └── steam2025/
        ├── cf_data/
        │   ├── train.txt
        │   ├── valid.txt
        │   ├── test.txt
        │   ├── seen_val.txt
        │   └── seen_test.txt
        ├── item_info/
        │   └── item_title.json
        ├── user_mapping.parquet
        ├── item_mapping.parquet
        └── dataset_stats.json
```

資料已完成格式轉換，不需要重新執行 `prepare_steam2025.py`。

## 2. 環境安裝

```bash
conda create -n alphafree python=3.9 -y
conda activate alphafree
pip install -r requirements.txt
pip install pyarrow

cd models/base
python setup.py build_ext --inplace
cd ../..
```


## 3. Preprocessing

先取得 [Llama-3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B) 的存取權限，並登入 Hugging Face。

```bash
huggingface-cli login
```


```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --phase preprocessing \
    --dataset steam2025 \
    --cuda 0 \
    --min_train_positives 2 \
    --K_c 3
```

預期輸出：

```text
data/steam2025/
├── item_info/
│   └── item_cf_embeds_LLAMA_array.npy
└── preprocessed_min2_kc3_llama/
    ├── user_interact_matrix.npz
    ├── aug_user_interact_matrix.npz
    └── item_cf_embeds_augmented.npy
```

預期資料統計：

| 項目 | 數量 |
|---|---:|
| Active Training Users | 54,001 |
| Active Training Items | 61,500 |
| Training Edges | 231,821 |
| Candidate Items | 86,360 |
| Language Embedding Shape | (86360, 4096) |

## 4. Smoke Test

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --phase train \
    --dataset steam2025 \
    --cuda 0 \
    --hidden_size 64 \
    --batch_size 128 \
    --neg_sample 32 \
    --min_train_positives 2 \
    --max_epoch 1 \
    --verbose 1 \
    --Ks 100 \
    --seed 42 \
    --saveID smoke_test
```


## 5. 正式訓練


```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --phase train \
    --dataset steam2025 \
    --cuda 0 \
    --hidden_size 64 \
    --batch_size 512 \
    --neg_sample 256 \
    --min_train_positives 2 \
    --max_epoch 50 \
    --verbose 1 \
    --patience 5 \
    --lr 0.0005 \
    --Ks 100 \
    --seed 42 \
    --saveID exp1_dim64_min2
```

## 6. 預期輸出

```text
weights/steam2025/AlphaFree/
└── exp1_dim64_min2/
    ├── args.txt
    ├── epoch=<best>.checkpoint.pth.tar
    ├── alphafree_training_log.csv
    ├── alphafree_results.csv
    ├── alphafree_candidates_val.parquet
    ├── alphafree_candidates_test.parquet
    ├── alphafree_user_embeddings.npz
    └── alphafree_item_embeddings.npz
```

