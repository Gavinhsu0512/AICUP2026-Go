# AI CUP 2026 圍棋棋力與風格預測競賽：程式碼

兩個競賽的完整程式碼，可以重現最後一次上傳的提交檔：

| 競賽 | 隊伍 | 最後一次上傳 | Public |
|---|---|---|---|
| 競賽一：從圍棋棋譜集辨識玩家 | TEAM_12354 | 2026-11-24 17:42:35 | 0.7999122 |
| 競賽二：從圍棋棋譜預測玩家棋力等級 | TEAM_12355 | 2026-11-20 20:07:21 | 0.6613744 |

方法說明見兩份報告。這裡只說明怎麼執行。

## 環境

- Windows 11、NVIDIA GPU（開發時用 RTX 4080 SUPER 16 GB）、Python 3.10
- PyTorch 2.6.0（CUDA 12.4 版）、NumPy 2.2.6、pandas 2.3.3、SciPy 1.15.3、scikit-learn 1.7.2

```
conda create -n aicup python=3.10
conda activate aicup
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

所有指令都在本資料夾（專案根目錄）執行。

## 資料

- 訓練集：`python tools/get_data.py` 會下載官方 v1.1，驗證 SHA-256 後解壓到 `training/`。
- 測試集：依 AIdea 測試集保密協議，本程式碼不附測試資料。請從 AIdea 下載官方測試集 CSV，放到 `tests/`。檔名維持官方原名：
  - `rank_prediction_test_{public,private}.csv`
  - `player_identification_{candidates,test,candidates2,test2}_{public,private}.csv`

## 附上的權重

`se_runs/` 內是最後一次上傳使用的網路權重。只保留模型權重與設定，不含最佳化器狀態。

| 檔案 | 用途 |
|---|---|
| `se_runs/se2/best.pt` | 棋力網路 SE（競賽二） |
| `se_runs/st3/best.pt` | 風格網路 st3（競賽一） |
| `se_runs/st4b/best.pt` | 風格網路 st4b（競賽一） |

GPU 訓練含有非確定性的運算，重新訓練的權重不會逐位元相同。要得到與上傳完全相同的結果，請用附上的權重，並略過下面標示「訓練」的步驟。`MANIFEST.txt` 列出每個檔案的 SHA-256。

## 共同前置步驟

```
python tools/get_data.py
python -c "import sys; sys.path.insert(0, 'tools'); import kg_features; kg_features.build_games()"
python tools/se_prep.py
```

第二行以固定亂數種子 2026 挑出 800 位校準玩家，名單存到 `kg_feats/games.csv`。他們的棋譜不參與任何網路訓練。競賽二的 `kg_features.py` 也會自動做這一步，已經跑過的話可以略過。

## 競賽一：玩家辨識

```
python tools/pid_prep.py
# 訓練（使用附上的權重時略過；se1 是 se2 的起點）
python tools/se_train.py --run se1 --budget-hours 16 --val-min 30 --workers 6
python tools/se_train.py --run se2 --init-from se1 --sym --lr 5e-4 --wd 0.01 --warmup 500 --budget-hours 1.35 --val-min 20
python tools/style_train.py --run st1 --init se1 --budget-hours 2.8
python tools/style_train.py --run st3 --init-from st1 --per-player 2 --games 96 --moves 16 --supcon 1 --tau 0.1 --lr 4e-4 --wd 0.05 --warmup 300 --val-min 15 --budget-hours 0.55
python tools/style_train.py --run st4 --init se2 --sym --games 64 --moves 16 --lr 1.5e-3 --wd 0.01 --val-min 15 --budget-hours 2.0
python tools/style_train.py --run st4b --init-from st4 --sym --games 64 --moves 16 --lr 6e-4 --wd 0.01 --val-min 20 --budget-hours 2.5
# 推論與融合
python tools/style_infer.py --run st3 --ckpt best --parts pid
python tools/style_infer.py --run st4b --ckpt best --parts pid
python tools/style_infer_sym.py --run st4b --syms 8 --pools pub2,priv2
python tools/merge_style.py --base style_st4b_best --test2 style_st4b_best_sym8 --out style_st4b_symm
python tools/pid_fp.py --predict --raw2 --assign test --alpha 0.08333333333333333 --w pre=0.09,own=0.75,cor=0.6,pt=0.36,rep=0.135,rown=1,rpre=0.09,rcor=0.6,rpt=0.27,hd=2.25,rown6=0,rpair=0.15,rrep=0.09,rcseq=0,r1st=1
python tools/pid_combine.py --predict --raw2-fp --style style_st3_best,style_st4b_symm --style-w 1,3 --t2fit --w 0.25 --assign test --sink2 0.35,3
```

輸出：`outputs/pid/submission_player_combo_raw2_st3+st4b_symm_sw1-3_t2fit_w0.25_assigntest_half_sink0.35n3.csv`（1,600 列）。上傳時請改名為官方規定的檔名。

訓練都可以用 `--stop-at HH:MM` 分成好幾次執行，下次會從 `se_runs/<run>/last.pt` 接續。

## 競賽二：棋力預測

```
python tools/kg_setup.py
python tools/kg_features.py
# 訓練（使用附上的權重時略過）
python tools/se_train.py --run se1 --budget-hours 16 --val-min 30 --workers 6
python tools/se_train.py --run se2 --init-from se1 --sym --lr 5e-4 --wd 0.01 --warmup 500 --budget-hours 1.35 --val-min 20
# 推論與校準
python tools/se_infer.py --run se2 --ckpt best --tta 4
python tools/rank_kg_model.py --se se2_best_tta4 --tag _se2r8b3 --reps 8 --reg bag=3
```

- `kg_setup.py` 從官方來源下載 KataGo v1.18.2（Windows CUDA 版）與兩個網路：`b18c384nbt-humanv0`（Human SL）與 `kata1-b18c384nbt-s9996604416-d4316597426`（主網路）。
- `kg_features.py` 用 KataGo 分析 21,677 盤棋，在 RTX 4080 SUPER 上約需 5 小時。可以用 `--stop-at HH:MM` 分次執行，會從中斷處繼續。
- 輸出：`outputs/kg/submission_rank_kg_se2r8b3.csv`（800 列）；交叉驗證結果在 `outputs/kg/rank_kg_cv_se2r8b3.json`。

## 重要模組的輸入與輸出

| 程式 | 輸入 | 輸出 |
|---|---|---|
| `tools/get_data.py` | 官方 release `aicup2026_go_training_v1.1.tar.xz`（自動下載） | `training/train_<等級>.csv`（10 個檔案） |
| `kg_features.build_games()` | `training/`、`tests/rank_prediction_test_*.csv` | `kg_feats/games.csv`（800 位校準玩家與測試題的棋譜清單）、`kg_feats/games_sgf.pkl` |
| `tools/se_prep.py` | `training/`、`kg_feats/games.csv`、`kg_feats/games_sgf.pkl` | `se_data/`（排除校準玩家後的訓練棋譜陣列、`players.csv`、校準與測試棋譜） |
| `tools/pid_prep.py` | `tests/player_identification_*.csv` | `se_data/pid_<池>_*.npz`（四個池的候選與查詢棋譜） |
| `tools/kg_setup.py` | KataGo v1.18.2 與兩個網路（自動下載） | `katago/` |
| `tools/kg_features.py` | `kg_feats/games.csv`、`kg_feats/games_sgf.pkl`、`katago/` | `kg_feats/`（逐手分析結果與每盤特徵，每 400 盤一個分塊，可中斷後接續） |
| `tools/se_train.py` | `se_data/`；接續訓練時另讀 `se_runs/<起點>/best.pt` | `se_runs/<run>/best.pt`（驗證最好）、`last.pt`（接續用） |
| `tools/se_infer.py` | `se_runs/se2/best.pt`、`se_data/` | `se_feats/se2_best_tta4.npz`（每盤的 SE 證據） |
| `tools/rank_kg_model.py` | `kg_feats/`、`se_feats/se2_best_tta4.npz`、`se_data/players.csv` | `outputs/kg/submission_rank_kg_<tag>.csv`、交叉驗證結果 `outputs/kg/rank_kg_cv_<tag>.json` |
| `tools/style_train.py` | `se_data/`、`se_runs/<起點>/best.pt` | `se_runs/<run>/best.pt`、`last.pt` |
| `tools/style_infer.py` | `se_runs/<run>/best.pt`、`se_data/pid_*` | `se_feats/style_<run>_best.npz`（每盤棋譜嵌入） |
| `tools/style_infer_sym.py` | 同上 | `se_feats/style_<run>_best_sym8.npz`（8 種對稱平均） |
| `tools/merge_style.py` | `se_feats/style_*.npz` | `se_feats/<out>.npz`（原測試集用單一方向、新增測試集用 8 種對稱平均） |
| `tools/pid_fp.py` | `tests/player_identification_*.csv` | `outputs/pid/fp_scores_*.npz`（每個池的指紋分數矩陣）與只用指紋的提交檔 |
| `tools/pid_combine.py` | `outputs/pid/fp_scores_*.npz`、`se_feats/style_*.npz`、`se_data/pid_*_cand.npz` | `outputs/pid/submission_player_combo_*.csv`（1,600 列） |

## 檔案說明

| 檔案 | 功能 |
|---|---|
| `aicup_common.py` | 共用的記錄工具與防止休眠 |
| `tools/get_data.py` | 下載並驗證官方訓練集 v1.1 |
| `tools/kg_setup.py`、`tools/kg_features.py` | 安裝 KataGo；挑選校準玩家；逐手分析（競賽二） |
| `tools/se_prep.py`、`tools/pid_prep.py` | 把棋譜打包成網路用的陣列 |
| `tools/se_data.py` | 盤面重建、輸入平面、棋盤對稱 |
| `tools/se_model.py` | 棋力網路 SE、風格網路、CosFace |
| `tools/se_train.py`、`tools/se_infer.py` | SE 網路訓練與推論 |
| `tools/rank_kg_model.py` | 競賽二的特徵、模擬題、交叉驗證與提交檔 |
| `tools/style_train.py`、`tools/style_infer.py`、`tools/style_infer_sym.py`、`tools/merge_style.py` | 風格網路訓練、嵌入推論、8 種對稱平均 |
| `tools/pid_fp.py`、`tools/pid_fp_raw.py`、`tools/pid_fp_tune.py` | 開局指紋記號、計分與權重調整 |
| `tools/pid_combine.py` | 競賽一的分數融合、匈牙利指派、Sinkhorn 與提交檔 |
| `tools/pid_t2eval.py`、`tools/pid_t2tune.py` | 新增測試集的混色模擬與參數搜尋 |
| `tools/calib_black_prep.py` | 校準玩家的黑棋棋譜，供早期的模擬使用 |
| `tools/make_release.py` | 產生本程式碼資料夾 |
| `experiments/` | 報告中提到、但沒有用在最後一次上傳的實驗程式，保留作為紀錄 |
