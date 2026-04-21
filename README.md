## Requirements:
Python 3.9+
numpy>=1.24
pillow>=9.0
matplotlib>=3.7

## 1. 训练
默认数据目录：
- `EuroSAT_RGB/`
默认输出目录：
- `eurosat_mlp/outputs/train_baseline`

```bash
conda activate eurosat
python run_train.py \
  --epochs 100 \
  --batch-size 128 \
  --lr 0.05 \
  --lr-decay 0.95 \
  --l2 1e-4 \
  --activation relu \
  --hidden-dims 512 256
```

## 2. 测试
```bash
python run_test.py \
  --checkpoint outputs/train_baseline/best_model.npz \
  --split-path outputs/train_baseline/split.json \
  --output-dir outputs/test_eval
```

测试结果保存在：
- `outputs/test_eval`

## 3. 超参数搜索

### 3.1 网格搜索
```bash
python run_search.py \
  --mode grid \
  --epochs 50 \
  --lr-values "0.1,0.05,0.01" \
  --l2-values "0,1e-4,1e-3" \
  --hidden-values "512-256,256-128,1024-512" \
  --activations "relu,tanh"
```

### 3.2 随机搜索
```bash
python run_search.py \
  --mode random \
  --random-trials 10 \
  --epochs 12
```

搜索结果保存在：
- `outputs/search/search_results.csv`
- `outputs/search/search_results.json`
- `outputs/search/search_summary.json`


