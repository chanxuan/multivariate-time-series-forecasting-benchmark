# Multivariate Time Series Forecasting Benchmark

**多変量時系列の予測精度と計算コストを比較する PyTorch ベンチマーク**

気象観測と電力消費のデータを使い、5つのモデルを4つの予測長で比較しました。データの分割方法、学習手順、評価指標をそろえた計40条件で誤差を分析し、96・720ステップ予測では同一GPUで処理時間とメモリ使用量も測定しました。

**主な結果**

- **予測精度**　4つの予測長でテストMSEを平均すると、WeatherではPatchTST（0.2546）、ElectricityではiTransformer（0.1761）が最も低い値を示しました。
- **推論時間**　Electricityの96ステップ予測では、iTransformerはPatchTSTよりパラメータ数が多い一方、1バッチの推論時間は18.93 msで、PatchTSTの53.77 msを下回りました（バッチサイズ32）。

[目的](#1-研究目的と問題設定) · [データと前処理](#2-データセットと前処理) · [モデル](#3-モデル構造の比較) · [予測精度](#4-予測精度) · [予測例](#5-予測例と誤差の内訳) · [計算効率](#6-計算効率と予測精度の比較) · [考察](#7-考察と今後の検証) · [再現手順](#8-リポジトリ構成と再現手順)

---

## 1. 研究目的と問題設定

変数ごとに独立して予測する手法と、複数の変数を組み合わせて予測する手法では、どのような条件で精度に差が出るのでしょうか。モデルを選ぶ際に、推論時間やGPUメモリの制約を加えると判断がどう変わるかも検討しました。

各モデルは、過去 $L=96$ ステップの $N$ 変数の観測値 $\mathbf{X}$ から、将来 $H$ ステップの全変数の値を一度に予測します。$\mathbf{M}$ は入力期間のカレンダー特徴量です。この特徴量を使うモデルは第3節の表に示します。

$$
\hat{\mathbf{Y}}_{t+1:t+H} = f_\theta\!\left(\mathbf{X}_{t-L+1:t},\, \mathbf{M}_{t-L+1:t}\right) \in \mathbb{R}^{H \times N}, \qquad H \in \{96, 192, 336, 720\}
$$

96ステップはWeatherでは16時間、Electricityでは4日間に相当します。観測間隔や変数の構成が異なるため、モデルの精度はデータセットごとに比較します。

---

## 2. データセットと前処理

| データセット | ドメイン | 変量数 ($N$) | サンプリング間隔 | 総ステップ数 | 時系列分割 (Train / Val / Test) | テスト窓数 ($H=96$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Weather** | 気象観測センサー（Max Planck） | 21 | 10 分 | 52,696 | 70% / 10% / 20% | 10,444 |
| **Electricity (ECL)** | 顧客別電力消費負荷（UCI） | 321 | 1 時間 | 26,304 | 70% / 10% / 20% | 5,165 |

Weatherには気温、気圧、湿度、風速など、単位や性質の異なる変数が含まれます。Electricityの各変数は、それぞれ異なる顧客の電力消費量です。

### 時系列の分割と標準化

1. [データの読み込み](src/dataset.py)では、CSVの行を時系列順に訓練・検証・テストに分けます。予測対象の期間は分割境界をまたぎません。検証・テストの先頭では、直前の区間の末尾96ステップを入力に使います。
2. `StandardScaler` で変数ごとの平均と標準偏差を訓練区間だけから求め、同じ値で検証・テスト区間を変換します。予測例のグラフでは元の単位に戻します。
3. 時刻の「時」、曜日、月内の日付、年初からの通算日をそれぞれ $[-0.5, 0.5]$ にスケーリングし、入力期間のカレンダー特徴量として使います。

現行のローダーはCSVの行順をそのまま使います。重複時刻の除去、欠測時刻の補完、欠測を示す値（`-9999` など）の置換は行っていません。

### 学習条件

| ハイパーパラメータ | Weather | Electricity |
| :--- | :---: | :---: |
| 入力長 / 予測長 | $L=96 \rightarrow H \in \{96, 192, 336, 720\}$ | $L=96 \rightarrow H \in \{96, 192, 336, 720\}$ |
| 最適化手法・学習率制御 | `AdamW`（$\text{lr}=3\times 10^{-4}$, $\text{wd}=10^{-4}$）＋ CosineAnnealing（$\eta_{\min}=0.05\,\text{lr}$） | 同左 |
| 損失関数・精度設定 | MSE Loss、FP16 混合精度（AMP）、勾配クリッピング（`max_norm=2.0`） | 同左 |
| バッチサイズ / 最大エポック数 / 早期終了の待機エポック数 | `32` / `15` / `5` | `32` / `25` / `6` |
| モデル選択・乱数シード | 検証MSEが最小のエポックを選択、`seed=42` 固定 | 同左 |

[学習スクリプト](scripts/run_benchmark.py)は検証MSEに基づいてモデルの重みを保存し、選択した重みを読み込んでテスト区間を評価します。学習の設定は [Weather](configs/weather.json) と [Electricity](configs/electricity.json) の各ファイルで確認できます。

---

## 3. モデル構造の比較

5つのモデルを[共通のインターフェース](src/models/__init__.py)から呼び出し、学習と評価の処理を共通化しました。表にはElectricityの96ステップ予測で学習するパラメータ数を示します。

```mermaid
flowchart LR
    X["過去96ステップの観測値"] --> A["DLinear ｜ 移動平均で分解"]
    X --> B["TCN ｜ 時間方向の畳み込み"]
    X --> C["Transformer ｜ 時刻ごとに注意を計算"]
    X --> D["PatchTST ｜ 変数ごとにパッチを比較"]
    X --> E["iTransformer ｜ 変数間で注意を計算"]
```

| モデル | 予測に使う情報と構造 | カレンダー特徴量 | パラメータ数 |
| :--- | :--- | :---: | ---: |
| [DLinear](src/models/dlinear.py) | 変数ごとに移動平均と残差に分解し、全変数で重みを共有する線形層で予測 | なし | 18.6K |
| [TCN](src/models/tcn.py) | 膨張率を1、2、4、8、16とした5つの畳み込みブロックで複数変数の履歴を処理 | あり | 662.2K |
| [Transformer](src/models/transformer.py) | 各時刻の観測値を1トークンにまとめ、時間方向に自己注意を計算 | あり | 1.76M |
| [PatchTST](src/models/vendor/PatchTST/) | 各変数を長さ16、ストライド8のパッチに分割し、変数ごとに自己注意を計算 | なし | 548.7K |
| [iTransformer](src/models/vendor/iTransformer/) | 各変数の履歴を1トークンにまとめ、カレンダー特徴量もトークンとして入力 | あり | 4.83M |

自己注意で扱うトークンの組み合わせは、1サンプル・1ヘッドあたり、Transformerでは $L^2$、PatchTSTでは $N P^2$、iTransformerでは $(N+4)^2$ 通りです。$P=12$ は各変数のパッチ数、4はカレンダー特徴量の数です。これらは注意スコアの個数で、モデル全体の計算量には埋め込みや出力層なども影響します。

DLinear以外の4モデルでは、入力窓ごとに各変数を正規化し、出力を元の尺度に戻します。PatchTSTとiTransformerには、各モデルの公式実装をこのリポジトリから呼び出せるように調整したコードを使用しています。

---

## 4. 予測精度

### 評価指標

[評価コード](src/metrics.py)では、標準化後の予測誤差を全テスト窓（$M$ 個）、全予測ステップ（$H$ 個）、全変数（$N$ 個）にわたって集計します。MSEは二乗誤差の平均、MAEは絶対誤差の平均です。

$$
\mathrm{MSE}=\frac{1}{MHN}\sum_{m,h,n} e_{mhn}^2,\qquad
\mathrm{MAE}=\frac{1}{MHN}\sum_{m,h,n}\lvert e_{mhn}\rvert,\qquad
e_{mhn}=\hat{y}_{mhn}-y_{mhn}
$$

- **予測区間別の誤差**　各予測期間を序盤・中盤・終盤に3等分し、それぞれのMSEを計算します。
- **周波数帯別の誤差**　各窓・各変数の予測誤差を時間方向に実フーリエ変換（`rFFT`）し、パーセバルの等式に基づいてMSEを2つの帯域に分けます。低周波側は直流成分と周期が12ステップ以上の成分です。境界の12ステップはWeatherでは2時間、Electricityでは12時間に相当します。

各行の最小値を**太字**、2番目に小さい値を*斜体*で示します。平均は4つの予測長を同じ重みで集計した値です。

### Weather（21変数）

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
| **4つの予測長の平均** | **MSE** | 0.2674 | 0.2908 | 0.3059 | **0.2546** | *0.2579* |
| | **MAE** | 0.3200 | 0.3093 | 0.3185 | **0.2780** | *0.2787* |

### Electricity（321変数）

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
| **4つの予測長の平均** | **MSE** | 0.2093 | 0.2003 | 0.2205 | *0.1925* | **0.1761** |
| | **MAE** | 0.2953 | 0.3043 | 0.3171 | *0.2771* | **0.2676** |

全40条件の[集計表](results/benchmark_summary.csv)と[各実験のログ](results/metrics/)には、検証MSE、選択したエポック、予測区間別・周波数帯別のMSEも記録しています。

---

## 5. 予測例と誤差の内訳

### 予測長ごとのMSEとMAE

![Multi-Horizon Metrics Comparison](assets/metrics_comparison.png)

### 96ステップ予測の例

テスト区間の内側から等間隔に8つの窓を選び、Weatherは3番目、Electricityは4番目の窓を表示しています。同じ期間の観測値を入力し、各モデルの予測値を元の単位に戻して実測値と比較しています。

#### Weatherの気温と相対湿度

![Weather Forecast Comparison](assets/forecast_weather_H96.png)

#### Electricityの電力消費量（系列 `OT` と `181`）

![Electricity Forecast Comparison](assets/forecast_electricity_H96.png)

### 予測区間別・周波数帯別のMSE

上段は96ステップ予測の序盤・中盤・終盤、下段は720ステップ予測の低周波・高周波の内訳です。

![Diagnostic Error Decomposition](assets/error_decomposition.png)

---

## 6. 計算効率と予測精度の比較

[計測スクリプト](scripts/profile_efficiency.py)では、各データセットと同じ形状の乱数入力を使い、NVIDIA GeForce RTX 4060 Laptop GPUで測定しました。バッチサイズは32、混合精度はFP16です。推論は15回のウォームアップ後、60回の処理の前後でCUDAを同期し、1バッチあたりの平均時間を求めました。データの読み込みや通信の時間は含みません。

表の**計算コストは96ステップ予測**、**右端のMSEは4つの予測長の平均**です。学習時の時間とピークメモリは順伝播と逆伝播の計測値で、オプティマイザによるパラメータ更新を含みません。[計測結果一覧](results/efficiency_profile.csv)には720ステップ予測の結果もあります。

| データセット | モデル | パラメータ数 | 推論時間 (ms/batch) | 推論速度 (samples/s) | 順伝播＋逆伝播 (ms/batch) | 学習時ピーク (MiB) | 4つの予測長の平均MSE |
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

## 7. 考察と今後の検証

### データセットによってモデルの順位はどう変わったか

Weatherでは、4つの予測長で平均したMSEがPatchTSTで0.2546、iTransformerで0.2579でした。差は0.0033と小さく、96・192ステップのMAEではiTransformerの方が低くなりました。どちらを選ぶかは、重視する予測長と評価指標によって変わります。

Electricityでは、4つの予測長すべてでiTransformerのMSEとMAEが最小でした。平均MSEは0.1761で、PatchTST（0.1925）より約8.5%、DLinear（0.2093）より約15.9%低い値です。

iTransformerが複数の顧客に共通する電力消費の周期を捉えた可能性があります。ただし、モデル間ではトークンの構成に加え、カレンダー特徴量の有無、埋め込み次元、パラメータ数も異なります。この仮説を検証するには、同じモデルで変数間の情報共有の有無だけを変えた比較が必要です。

### 予測区間と周波数帯から見た誤差

WeatherのPatchTSTでは、96ステップ予測のMSEは序盤の0.1180から終盤の0.2116に増えました。720ステップ予測では、総MSEが0.3530、そのうち低周波成分が0.3312（約93.8%）でした。この帯域には平均水準のずれや周期的な変動も含まれるため、誤差の原因を特定するには、変数別に予測と実測の差を調べる必要があります。

Weatherの720ステップ予測では、DLinearのMSE（0.3501）がPatchTST（0.3530）をわずかに下回りました。一方、MAEはDLinearが0.3882、PatchTSTが0.3463でした。評価指標によって順位が変わる理由を調べるには、特に誤差の大きかった時点や変数を比較するのが次の課題です。

Electricityの96ステップ予測では、低周波成分のMSEはDLinearが0.1553、PatchTSTが0.1309、iTransformerが0.1123でした。この差が周期のずれと振幅のずれのどちらに由来するかは、今回の集計だけでは判断できません。

### パラメータ数と推論時間の関係

Electricityの96ステップ予測で、PatchTSTのパラメータ数は約55万、iTransformerは約483万でした。一方、PatchTSTの推論時間はiTransformerの約2.84倍、順伝播・逆伝播時のピークメモリは約2.09倍でした。Weatherの同じ予測長では、PatchTSTが6.48 ms、iTransformerが5.03 msで、差は1.45 msでした。

今回のPatchTSTの実装は、バッチと変数の軸をまとめて処理します。1バッチあたりの系列数はWeatherで672（32 × 21）、Electricityで10,272（32 × 321）です。処理する系列数の違いは、実測した時間差を調べる際の手がかりになります。モデル選定時には、対象とする変数の数とバッチサイズで実際に計測するのが有用です。

Electricityで処理時間を優先する場合は、DLinearも比較候補です。96ステップ予測では、DLinearは1バッチ0.79 msでMSEが0.1945、iTransformerは18.93 msでMSEが0.1481でした。許容できる予測誤差と処理時間を先に決めると、両者を同じ基準で評価できます。

### 銀行業務への応用を考える場合

例えば、地域別の入出金額を予測して資金計画に使う場合、全期間の平均誤差が小さくても、月末の出金を大きく過小評価すると必要な資金を確保できない可能性があります。そこで、次の観点から検証を設計します。

| 確かめたいこと | 検証方法 |
| :--- | :--- |
| 資金需要が高まる日に過小予測が集中するか | 給料日や月末と通常日に分け、過小予測の頻度と金額を比較する |
| 複数地域の情報を使う効果があるか | 地域ごとの予測と地域間で情報を共有する予測を、同じ期間・入力条件で比較する |
| 必要な時刻までに予測を更新できるか | 対象系列数に合わせて、前処理から予測結果の保存までの所要時間を測る |

今回の実験に銀行の取引データは含まれていません。上記は金融データを使う場合の検証案です。

### 今回の限界と次の実験

各条件の学習は乱数シード42の1回で、訓練・検証・テストの分割も1通りです。複数のシードと予測起点で再評価し、モデル間の差がどの程度安定しているかを確認する必要があります。今後は、予測時点で分かっている祝日などの情報を加えた比較や、分位点予測による過小予測リスクの評価も検討します。

---

## 8. リポジトリ構成と再現手順

| 内容 | ファイル・ディレクトリ |
| :--- | :--- |
| データの読み込みとモデル定義 | [src/dataset.py](src/dataset.py) · [src/models/](src/models/) |
| 学習条件・学習・評価 | [configs/](configs/) · [run_benchmark.py](scripts/run_benchmark.py) · [metrics.py](src/metrics.py) |
| 計算コストの測定 | [profile_efficiency.py](scripts/profile_efficiency.py) |
| 結果の集計と作図 | [export_results.py](scripts/export_results.py) · [generate_plots.py](scripts/generate_plots.py) |
| 実験ログ・集計表・図 | [results/metrics/](results/metrics/) · [results/](results/) · [assets/](assets/) |

### 実行手順

リポジトリのルートで実行します。保存済みの結果は[集計表](results/benchmark_summary.csv)から確認できます。最初の動作確認では、結果を `runs/check` に分けて保存します。

```bash
pip install -r requirements.txt

# まず1条件で動作を確認し、出力を分けて保存
python scripts/run_benchmark.py --models DLinear --datasets weather --horizons 96 --auto_download --out_dir runs/check
```

以下は全40条件を対象に、学習・計測・集計・作図を行う例です。必要な出力がすでにある条件はスキップされます。`--save_predictions` は96ステップ予測のグラフ用に予測例を保存します。全条件を再学習する場合は `run_benchmark.py` に `--overwrite` を追加してください。`results/` と `assets/` に出力するため、元の結果を保持したい場合は別の作業コピーで実行してください。

```bash
python scripts/run_benchmark.py \
  --models DLinear TCN Transformer PatchTST iTransformer \
  --datasets weather electricity \
  --horizons 96 192 336 720 \
  --auto_download \
  --save_predictions

python scripts/profile_efficiency.py
python scripts/export_results.py
python scripts/generate_plots.py
```

データは `--auto_download` で[公開ミラー](https://huggingface.co/datasets/pkr7098/time-series-forecasting-datasets)から取得できます。入力ファイルは `datasets/weather.csv` と `datasets/electricity.csv` です。データの版、ライブラリ、GPUなどの違いによって数値が変わる場合があります。

---

## 参考文献

1. Zeng, A., Chen, M., Zhang, L., & Xu, Q. (2023). *Are Transformers Effective for Time Series Forecasting?* AAAI 2023.
2. Bai, S., Kolter, J. Z., & Koltun, V. (2018). *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling.* arXiv:1803.01271.
3. Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS 2017.
4. Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers (PatchTST).* ICLR 2023.
5. Liu, Y., Hu, T., Zhang, H., Wu, H., Wang, S., Ma, L., & Long, M. (2024). *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting.* ICLR 2024.

## ライセンス

本プロジェクトには [MIT License](LICENSE) を適用しています。外部実装のライセンスは [PatchTST](src/models/vendor/PatchTST/LICENSE) と [iTransformer](src/models/vendor/iTransformer/LICENSE) を参照してください。
