# Multivariate Time Series Forecasting Benchmark

<p align="center">
  <strong>線形分解・膨張因果畳み込み・3世代の Transformer アーキテクチャを統一プロトコルで比較する多変量時系列予測ベンチマーク</strong>
</p>

<p align="center">
  <a href="#1-研究目的と問題設定">研究目的・問題設定</a> •
  <a href="#2-データセットとリーク防止前処理">データ前処理</a> •
  <a href="#3-モデル構造の比較">モデル構造</a> •
  <a href="#4-評価指標とベンチマーク結果msemae">MSE・MAE 結果</a> •
  <a href="#5-予測結果および誤差診断の可視化">予測結果可視化</a> •
  <a href="#6-計算効率と予測精度の比較">計算効率比較</a> •
  <a href="#7-実験結果の分析と個人的な考察">分析・考察</a>
</p>

---

## 1. 研究目的と問題設定

多変量時系列予測は、金融・銀行業務（資金需要・流動性予測、取引件数や預金残高推移の予測、リスク指標のモニタリング）、電力需要予測、気象センサー監視など幅広い実務領域で中核となるモデリング技術です。近年の深層時系列予測モデルは、膨張因果畳み込み（**TCN**）や従来の時間軸自己注意機構（**Transformer**）から、トレンド・季節分解に基づく軽量線形モデル（**DLinear**）、チャネル独立パッチ分割（**PatchTST**）、そして変数軸トークン化による転置型注意機構（**iTransformer**）へと急速なパラダイム転換を遂げてきました。

しかしながら、既存論文間ではデータ分割境界・正規化手法・学習率スケジューラ・実行ハードウェアが一致していないケースが多く、各手法の本質的な精度優位性と実運用コストを公正に比較することが困難です。**本プロジェクトでは、データリークを完全に排除した単一の PyTorch 実験プロトコルを構築し、代表的な 5 つのベースラインモデルを 2 つの公開データセット（Weather / Electricity）および 4 つの予測ホライズン（$H \in \{96, 192, 336, 720\}$）で網羅的に検証すること**を目的としています。

標準的な点予測精度（**MSE・MAE**）に加え、以下の多角的な診断・実務評価を実施しています：

- **ホライズン区間別の誤差劣化分析**（予測区間を Near / Mid / Far の 3 区間に分割した MSE 推移）
- **周波数領域の誤差分解**（Parseval の定理に基づく rFFT 低周波トレンド誤差 vs. 高周波変動誤差）
- **同一 GPU 環境下での計算効率プロファイリング**（学習パラメータ数・推論レイテンシ・スループット・ピーク VRAM）

### 問題設定（数式定義）

$N$ 変量の過去観測系列 $\mathbf{X}_{t-L+1:t} \in \mathbb{R}^{L \times N}$（入力ウィンドウ長 $L = 96$）および周期カレンダー特徴量 $\mathbf{M}_{t-L+1:t} \in \mathbb{R}^{L \times d_m}$ が与えられたとき、予測モデル $f_\theta$ は未来 $H$ ステップ分の全 $N$ 変量軌道を直接予測します：

$$\hat{\mathbf{Y}}_{t+1:t+H} = f_\theta\!\left(\mathbf{X}_{t-L+1:t},\, \mathbf{M}_{t-L+1:t}\right) \in \mathbb{R}^{H \times N}, \qquad H \in \{96, 192, 336, 720\}.$$

全アーキテクチャで直接多ステップ予測（Direct Multi-Horizon Forecasting）を採用することで、自己回帰的な誤差蓄積の影響を排し、アーキテクチャ固有の表現力を純粋に比較できる設計としています。

---

## 2. データセットとリーク防止前処理

### 対象公開データセット

| データセット | ドメイン | 変量数 ($N$) | サンプリング間隔 | 総ステップ数 | 時系列分割 (Train / Val / Test) | テスト窓数 ($H=96$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Weather** | 気象観測センサー（Max Planck） | 21 | 10 分 | 52,696 | 70% / 10% / 20% | 10,444 |
| **Electricity (ECL)** | 顧客別電力消費負荷（UCI） | 321 | 1 時間 | 26,304 | 70% / 10% / 20% | 5,165 |

構造的特性が対照的な 2 種類のデータセットを選定しています：
- **Weather**：**低次元（$N=21$）・物理的異質性が高い**データ（気温・気圧・湿度・風速・日射量など）。チャネル間の線形相関が弱く、非定常なレジームシフトが頻発します。
- **Electricity**：**高次元（$N=321$）・変量間の強結合**データ。数百の顧客負荷が共通の日周期および平日・週末サイクルに強く連動します。

### データ前処理パイプライン（`src/dataset.py`）

1. **厳格な時系列順分割**：未来情報の混入を防ぐため、時間順に 70% / 10% / 20% へ分割しています。検証・テストセットでは先頭サンプルの予測に必要な直前 $L=96$ ステップのみを境界コンテキストとして参照します。
2. **データリーク完全防止の標準化**：`StandardScaler` は**訓練データ区間（`values[:num_train]`）のみで fit** し、その統計量を用いて検証・テストデータを変換しています。さらに、予測波形の解釈性を高めるため、スケーラーを保持して物理単位（°C, %, kW）への逆変換に対応しています。
3. **周期カレンダー特徴量**：時刻・曜日・日・年間通算日（`hour_of_day`, `day_of_week`, `day_of_month`, `day_of_year`）の 4 次元特徴量を $[-0.5, 0.5]$ に正規化し、時間特徴を扱うモデル（`TCN`, `Transformer`, `iTransformer`）へ入力しています。
4. **インスタンス正規化（RevIN）**：訓練期間とテスト期間間の分布シフト（非定常性）を緩和するため、`TCN`・`Transformer`・`PatchTST`・`iTransformer` ではウィンドウ単位の標準化・逆標準化を適用し、`DLinear` は原論文（AAAI 2023）の移動平均分解構造を忠実に採用しています。

### 統一学習プロトコル

| ハイパーパラメータ | Weather | Electricity |
| :--- | :---: | :---: |
| 入力長 / 予測長 | $L=96 \rightarrow H \in \{96, 192, 336, 720\}$ | $L=96 \rightarrow H \in \{96, 192, 336, 720\}$ |
| 最適化手法・学習率制御 | `AdamW`（$\text{lr}=3\times 10^{-4}$, $\text{wd}=10^{-4}$）＋ CosineAnnealing（$\eta_{\min}=0.05\,\text{lr}$） | 同左 |
| 損失関数・精度設定 | MSE Loss、FP16 混合精度（AMP）、勾配クリッピング（`max_norm=2.0`） | 同左 |
| Batch Size / Epochs / Patience | `32` / `15` epochs / patience `5` | `32` / `25` epochs / patience `6` |
| モデル選択・乱数シード | 純粋な検証データ MSE（`val_mse`）最良エポックを選択、`seed=42` 固定 | 同左 |

---

## 3. モデル構造の比較

多変量時系列予測の設計思想の変遷を体系的に網羅する **5 つのベースラインアーキテクチャ** を統一インターフェース（`src/models/`）で実装しています：

```mermaid
flowchart LR
    X["多変量履歴ウィンドウ (B, L=96, N)"] --> A["DLinear (2023)<br/>移動平均トレンド・季節分解 + 線形写像"]
    X --> B["TCN (2018)<br/>5層膨張因果 Conv1D (受容野=125)"]
    X --> C["Transformer (2017)<br/>時間ステップ単位の自己注意機構"]
    X --> D["PatchTST (2023)<br/>局所パッチ分割 + チャネル独立注意機構"]
    X --> E["iTransformer (2024)<br/>転置変数トークン + 変数間自己注意機構"]
```

| モデル | 参考文献 | コアとなる帰納バイアス | トークン化 / 特徴抽出軸 | 変数間依存の扱い | 計算量の支配項 | パラメータ数 ($H=96$, ECL) |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: |
| **DLinear** | AAAI 2023 | 移動平均によるトレンド・季節成分分解＋独立した線形時間射影 | 時間軸の線形写像 | チャネル独立（重み共有） | $O(L \cdot H)$ | 18.6K |
| **TCN** | Bai et al. 2018 | 5 層指数膨張因果 Conv1D（$d \in \{1,2,4,8,16\}$、受容野 $125 > 96$）＋残差＋RevIN | 多スケール因果畳み込み＋1×1 混合 | 多変量ミキシング | $O(L \cdot C^2)$ | 662.2K |
| **Transformer** | NeurIPS 2017 | 3 層 Pre-LN 時間軸 Encoder＋正弦波位置符号化＋時間特徴＋RevIN | 単一時刻トークン（$L$ 個） | 埋め込み層での線形圧縮 | $O(L^2 \cdot d)$ | 1.76M |
| **PatchTST** | ICLR 2023 | 時間パッチ分割（`patch_len=16, stride=8`）＋3 層 Encoder＋RevIN | 局所時間パッチ（$P=12$） | チャネル独立（`B×N` 並列） | $O(N \cdot P^2 \cdot d)$ | 548.7K |
| **iTransformer** | ICLR 2024 | 転置埋め込み（各変数の全履歴を 1 トークン化）＋3 層 Encoder＋RevIN | 変数単位トークン（$N$ 個） | 明示的多頭変数間注意機構 | $O(N^2 \cdot d)$ | 4.83M |

> **PatchTST** および **iTransformer** は公式リポジトリの実装を元ライセンス保持の上で `src/models/vendor/` に格納し、妥協のないベースライン精度を担保しています。

---

## 4. 評価指標とベンチマーク結果（MSE・MAE）

### 評価指標の定義（`src/metrics.py`）

標準的な時系列予測ベンチマーク慣例に従い、標準化空間の全テストサンプル・全ホライズン・全変量に対して **MSE** および **MAE** を算出しています：

$$\text{MSE} = \frac{1}{M H N}\sum_{m=1}^{M}\sum_{h=1}^{H}\sum_{n=1}^{N}\left(\hat{y}_{m,h,n} - y_{m,h,n}\right)^2, \qquad \text{MAE} = \frac{1}{M H N}\sum_{m=1}^{M}\sum_{h=1}^{H}\sum_{n=1}^{N}\left|\hat{y}_{m,h,n} - y_{m,h,n}\right|.$$

あわせて誤差の発生メカニズムを解明するため、以下の 2 つの厳密分解指標を同時算出しています：
1. **区間別 MSE（Near / Mid / Far）**：予測区間 $[1, H]$ を 3 等分し、$\text{MSE} = \frac{1}{3}(\text{MSE}_{\text{near}} + \text{MSE}_{\text{mid}} + \text{MSE}_{\text{far}})$ として遠方ホライズンでの劣化率を定量化。
2. **スペクトル MSE 分解（Low-Freq / High-Freq）**：予測誤差系列に時間軸 rFFT を適用し、Parseval の定理により $\text{MSE} = \text{MSE}_{\text{low-freq}} + \text{MSE}_{\text{high-freq}}$ へ厳密分解。

### 表 1：Weather データセット結果（$N=21, L=96$）

各ホライズンの最良値を**太字**、次点を*斜体*で示しています。

| 予測長 ($H$) | 指標 | DLinear | TCN | Transformer | PatchTST | iTransformer |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **96** | MSE | 0.1953 | 0.2000 | 0.1822 | **0.1717** | *0.1723* |
| | MAE | 0.2550 | 0.2461 | 0.2330 | *0.2139* | **0.2113** |
| **192** | MSE | 0.2417 | 0.2353 | 0.2855 | **0.2192** | *0.2204* |
| | MAE | 0.3041 | 0.2766 | 0.3075 | *0.2557* | **0.2555** |
| **336** | MSE | 0.2825 | 0.3123 | 0.3284 | **0.2746** | *0.2814* |
| | MAE | 0.3326 | 0.3271 | 0.3388 | **0.2960** | *0.2987* |
| **720** | MSE | **0.3501** | 0.4155 | 0.4277 | *0.3530* | 0.3575 |
| | MAE | 0.3882 | 0.3875 | 0.3944 | **0.3463** | *0.3494* |
| **4 歩長平均** | **MSE** | 0.2674 | 0.2908 | 0.3059 | **0.2546** | *0.2579* |
| | **MAE** | 0.3200 | 0.3093 | 0.3185 | **0.2780** | *0.2787* |

### 表 2：Electricity データセット結果（$N=321, L=96$）

| 予測長 ($H$) | 指標 | DLinear | TCN | Transformer | PatchTST | iTransformer |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **96** | MSE | 0.1945 | 0.1773 | 0.1800 | *0.1686* | **0.1481** |
| | MAE | 0.2771 | 0.2815 | 0.2848 | *0.2544* | **0.2399** |
| **192** | MSE | 0.1938 | 0.1959 | 0.1983 | *0.1767* | **0.1679** |
| | MAE | 0.2797 | 0.2999 | 0.3022 | *0.2629* | **0.2589** |
| **336** | MSE | 0.2067 | 0.1994 | 0.2327 | *0.1922* | **0.1801** |
| | MAE | 0.2957 | 0.3054 | 0.3344 | *0.2785* | **0.2737** |
| **720** | MSE | 0.2422 | *0.2286* | 0.2712 | 0.2324 | **0.2084** |
| | MAE | 0.3289 | 0.3302 | 0.3471 | *0.3126* | **0.2981** |
| **4 歩長平均** | **MSE** | 0.2093 | 0.2003 | 0.2205 | *0.1925* | **0.1761** |
| | **MAE** | 0.2953 | 0.3043 | 0.3171 | *0.2771* | **0.2676** |

> 全 40 実験の詳細ログ（検証 MSE・最良エポック・区間別 MSE・周波数分解 MSE）は [`results/benchmark_summary.csv`](results/benchmark_summary.csv) に収録しています。

---

## 5. 予測結果および誤差診断の可視化

### 5.1 予測ホライズン別の精度推移（MSE・MAE）

![Multi-Horizon Metrics Comparison](assets/metrics_comparison.png)

### 5.2 実測値 vs. 各モデル予測波形の比較（物理単位・$L=96 \rightarrow H=96$）

#### Weather テスト区間（気温 `T (degC)`・相対湿度 `rh (%)`）

![Weather Forecast Comparison](assets/forecast_weather_H96.png)

#### Electricity テスト区間（代表顧客の時間別電力負荷 `kW`）

![Electricity Forecast Comparison](assets/forecast_electricity_H96.png)

### 5.3 ホライズン劣化と周波数スペクトル誤差分解

![Diagnostic Error Decomposition](assets/error_decomposition.png)

---

## 6. 計算効率と予測精度の比較

実運用における推論レイテンシとメモリ要件を公正に評価するため、同一環境（**NVIDIA GeForce RTX 4060 Laptop GPU**、`batch_size=32`、FP16 AMP、ウォームアップ後 60 回 CUDA 同期計測）で全 5 モデルをプロファイリングしました（`scripts/profile_efficiency.py`）：

| データセット | モデル | パラメータ数 ($H=96$) | 推論レイテンシ (ms/batch) | 推論スループット (samples/s) | 学習 1 Step (ms) | 学習ピーク VRAM (MiB) | 4 歩長平均 MSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Weather** ($N=21$) | **DLinear** | **18.6K** | **0.81** | **39,455** | **2.83** | **18.4** | 0.2674 |
| | **TCN** | 469.9K | 6.73 | 4,752 | 16.54 | 50.1 | 0.2908 |
| | **Transformer** | 1.60M | 5.54 | 5,778 | 15.26 | 121.0 | 0.3059 |
| | **PatchTST** | 548.7K | 6.48 | 4,940 | 18.39 | 183.4 | **0.2546** |
| | **iTransformer** | 4.83M | 5.03 | 6,360 | 15.26 | 118.5 | *0.2579* |
| **Electricity** ($N=321$) | **DLinear** | **18.6K** | **0.79** | **40,752** | **1.75** | **48.4** | 0.2093 |
| | **TCN** | 662.2K | 4.61 | 6,947 | 12.02 | 82.7 | 0.2003 |
| | **Transformer** | 1.76M | 5.33 | 6,005 | 12.03 | 146.3 | 0.2205 |
| | **PatchTST** | 548.7K | 53.77 | 595 | 140.20 | 2,503.0 | *0.1925* |
| | **iTransformer** | 4.83M | 18.93 | 1,690 | 67.92 | 1,198.2 | **0.1761** |

![Efficiency vs Accuracy Pareto Frontier](assets/efficiency_vs_accuracy.png)

---

## 7. 実験結果の分析と個人的な考察

### 実験から得られた 4 つの重要な知見

1. **「チャネル独立」と「変数間依存モデリング」の優劣はデータの物理構造に強く依存する**
   - **Weather（$N=21$）** では各変数が物理的性質の異なるセンサー値であり、チャネル間の線形結合が弱く非定常変動も大きいため、チャネル独立パッチ分割によって疑似相関への過学習を抑える **PatchTST** が 4 歩長平均で最良（MSE **0.2546** / MAE **0.2780**）を記録しました。
   - 一方、**Electricity（$N=321$）** では多数の顧客負荷が共通の生活リズム・曜日周期に強く同期するため、変数間の相関構造を明示的に捉える **iTransformer** が全 4 ホライズンで圧倒的 1 位となり、4 歩長平均 MSE で PatchTST 比 **-8.5%**（`0.1761 vs. 0.1925`）、DLinear 比 **-15.9%**（`0.2093`）を達成しました。さらに、1×1 畳み込みで変数混合を行う **TCN** も Electricity では DLinear を上回っており（`0.2003 vs. 0.2093`）、高次元強結合パネルにおけるクロスチャネル情報の重要性が裏付けられました。

2. **Attention の深さよりも「何を 1 トークンと定義するか」が支配的である**
   - Zeng et al. (2023) の指摘と整合的に、従来の時間ステップ型 **Transformer** は両データセットで最下位（Weather `0.3059`、Electricity `0.2205`）に沈み、わずか 18.6K パラメータの **DLinear** にも敗北しました。単一時刻の全変数を 1 ベクトルに押し込む構造ではチャネル固有のトレンド情報が混濁し、Weather では 1 エポック目で即座に過学習して早期終了する現象が確認されました。
   - 対照的に、同一の Transformer Encoder 骨格でありながらトークン定義を「局所時間パッチ（**PatchTST**）」や「変数全体の系列表現（**iTransformer**）」へ切り替えるだけで、予測性能が劇的に改善しました。

3. **スペクトル分解によって長ホライズン誤差の正体が浮き彫りになった**
   - Parseval rFFT 分解の結果、`Weather H=720` では**総 MSE の 93% 以上が低周波トレンド・ベースラインドリフトに起因**しており（PatchTST: 低周波 MSE `0.3312` / 総 MSE `0.3530`）、高周波変動誤差は全 5 モデルでほぼ同一（`0.0217–0.0225`）に張り付いています。
   - このため超長期の `Weather H=720` では、低分散な線形トレンド外挿を行う **DLinear** が MSE（`0.3501`）で PatchTST（`0.3530`）をわずかに上回る現象も生じます（ただし波形再現性を反映する MAE では PatchTST `0.3463` が DLinear `0.3882` を大きく凌駕）。
   - 一方 `Electricity H=96` では、**iTransformer** が低周波 MSE を DLinear 比 **-27.7%**（`0.1123 vs. 0.1553`）、PatchTST 比 **-14.2%**（`0.1309`）まで圧縮しており、変数間注意機構が共有周期の位相・振幅アライメントを大幅に改善していることが確認できました。

4. **「パラメータ数の少なさ ≠ 推論コストの低さ」（実運用上の重要な罠）**
   - 同一 GPU プロファイリングから得た実務上最も重要な示唆として、`Electricity (N=321, H=96)` における **PatchTST のパラメータ数は iTransformer の約 1/8.8（548.7K vs. 4.83M）** であるにもかかわらず、実際の推論レイテンシは **2.84 倍遅く（53.77 ms vs. 18.93 ms）**、学習ピーク VRAM も **2.09 倍大きい（2,503 MiB vs. 1,198 MiB）** という逆転現象が発生します。
   - これはチャネル独立設計が入力 `(B, L, N)` を `B×N = 10,272` 本の並列バッチへ展開するため、活性化メモリと Attention 計算量が $N \times P^2$ で膨張するためです。また **DLinear** は 1 バッチあたり **0.79 ms**（毎秒 4 万サンプル超）・VRAM 48 MiB で動作し、精度・速度比で極めて優秀な初期ベースラインであることが定量的に示されました。

### 金融・事業データへの実務適用におけるモデル選定指針

| 業務シナリオの特性 | 推奨ベースライン | 選定理由 |
| :--- | :--- | :--- |
| 超低レイテンシ・大規模アカウント／SKU 単位の一括予測（数万系列規模） | **DLinear** | サブミリ秒推論・極小メモリ・過学習耐性が高く、プロダクション導入時の第一ベンチマークとして最適。 |
| 中・低次元の異質指標予測（マクロ経済指標＋事業 KPI、$N \le 50$） | **PatchTST** | チャネル独立パッチ＋RevIN により、相関が弱く非定常な系列に対しても高い汎化性能を維持。 |
| 高次元・強結合パネル予測（地域・セグメント別資金フロー、連動取引量、$N \sim 100\text{–}500$） | **iTransformer** | 系列間の共変動を捉えて最高精度を達成しつつ、高次元領域では PatchTST より高速・省メモリ。 |
| 厳格なオンライン因果制約・エッジ推論環境 | **TCN** | 厳密な因果受容野と高速な Conv1D カーネル（約 4.6 ms/batch）により省リソースで安定稼働。 |

### 現状の限界と今後の拡張方針

- **点予測から確率・分位点予測への拡張**：銀行の流動性管理やリスク計量では期待値（MSE）だけでなくテールリスク（P90/P99 分位点区間）が不可欠であるため、Quantile Loss や Conformal Prediction による不確実性較正（Calibration）への拡張が有効です。
- **未来既知の外生変数（イベント・祝日・金利変更等）の統合**：金融取引や資金移動は給料日・月末・祝日・キャンペーンなど事前に既知の外生要因に強く影響されるため、これらを組み込む共変量エンコーダの追加が実務精度をさらに引き上げます。
- **ローリング起点クロスバリデーション（Rolling-Origin CV）**：単一の 70/10/20 分割に加え、複数時点のローリングバックテストを導入することで、市場環境変化（レジームシフト）に対する堅牢性をより厳密に検証できます。

---

## 8. リポジトリ構成と再現手順

```text
multivariate-time-series-forecasting-benchmark/
├── configs/                  # Weather / Electricity 統一実験設定
├── src/
│   ├── dataset.py            # リーク防止 StandardScaler・70/10/20 分割・自動ダウンロード
│   ├── metrics.py            # MSE・MAE・区間別 MSE・rFFT スペクトル誤差分解
│   └── models/
│       ├── __init__.py       # 統一モデルレジストリ (build_model)
│       ├── dlinear.py        # DLinear (AAAI 2023)
│       ├── tcn.py            # 膨張因果 TCN + RevIN
│       ├── transformer.py    # 従来型時間軸 Transformer + RevIN
│       └── vendor/           # 公式 PatchTST (ICLR 2023) / iTransformer (ICLR 2024)
├── scripts/
│   ├── run_benchmark.py      # 全 5 モデル統一学習・評価スクリプト（--auto_download 対応）
│   ├── profile_efficiency.py # 同一 GPU 推論遅延・スループット・ピーク VRAM 計測
│   ├── export_results.py     # JSON ログを benchmark_summary.csv へ集計
│   └── generate_plots.py     # assets/ 配下の全 5 枚の可視化グラフを再生成
├── results/
│   ├── benchmark_summary.csv # 全 40 実験結果サマリー
│   ├── efficiency_profile.csv# RTX 4060 計算効率プロファイル
│   └── metrics/              # 各実験の JSON 詳細ログ（40 ファイル）
└── assets/                   # 高解像度ベンチマーク・診断可視化画像
```

### クイックスタート

```bash
# 1. 依存パッケージのインストール
pip install -r requirements.txt

# 2. 全 5 モデル × 2 データセット × 4 ホライズンのベンチマーク実行（データ自動取得）
python scripts/run_benchmark.py \
  --models DLinear TCN Transformer PatchTST iTransformer \
  --datasets weather electricity \
  --horizons 96 192 336 720 \
  --auto_download \
  --save_predictions

# 3. 同一 GPU 上での推論レイテンシ・スループット・VRAM 計測
python scripts/profile_efficiency.py

# 4. 結果テーブルの集計と全 5 枚の可視化グラフ生成
python scripts/export_results.py
python scripts/generate_plots.py
```

---

## 参考文献

1. Zeng, A., Chen, M., Zhang, L., & Xu, Q. (2023). *Are Transformers Effective for Time Series Forecasting?* AAAI 2023.
2. Bai, S., Kolter, J. Z., & Koltun, V. (2018). *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling.* arXiv:1803.01271.
3. Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS 2017.
4. Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers (PatchTST).* ICLR 2023.
5. Liu, Y., Hu, T., Zhang, H., Wu, H., Wang, S., Ma, L., & Long, M. (2024). *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting.* ICLR 2024.

## ライセンス

本プロジェクトは [MIT License](LICENSE) の下で公開されています。`src/models/vendor/` 配下の公式ベースライン実装は、それぞれの元リポジトリのライセンスに従います。
