# SST Anomaly Inpainting

ひまわりの海面水温（SST）画像の雲による欠損を補完する、PyTorchによる研究用実装です。

**現在の確認対象は「9時刻の観測平均＋最近傍補間を基準SSTとするアノマリーGAN」です。** 平均推定ネットワークを省略し、JCOPEの毎時SSTを識別器の実画像に使います。全域方式も実装していますが、データ読み込み時の計算負荷が大きいため、現在は256×256パッチ方式で動作と学習を確認しています。

平原論文を参考にした変更手法であり、論文の完全再現や欠損領域での精度を保証するものではありません。RAFT・DFCの追加特徴実験と、固定した既存GANの後段へ接続する局所フロー補正を別経路で実装しています。後段方式の手順と制約は [局所フロー補正](docs/README_FLOW_REFINEMENT.md) を参照してください。

## 方式を選ぶ設定ファイル

| 設定 | 基準SST | 学習 | 推論 |
|---|---|---|---|
| `config_temporal_mean_patch.yaml` | パッチ内の9時刻平均＋最近傍補間 | アノマリーのみ | パッチ復元。現在の確認用 |
| `config.yaml` | 平均推定ネットワークの推定週平均 | 平均推定→アノマリー | 従来のパッチ復元 |

`main.py`の既定値は`config.yaml`です。**新方式は必ず`--config`で指定してください。** コマンドラインのエポック数などによる上書きを含め、実際に使用した設定が実験フォルダの`config.yaml`へ保存されます。サーバーへコードと設定を転送した後、その内容を確認してください。

## 現在のネットワークと入出力

```text
同じ位置・6時間間隔のSST 9枚 ＋ 各時刻の観測マスク
    │
    ├─ 有効な観測だけを画素ごとに平均 → 平均画像1枚
    │      └─ 残った欠損だけ最近傍補間 → 基準SST 1枚
    │
    └─ 各時刻のSST − 基準SST → 偏差9枚 ＋ 観測マスク
                                  ↓
                         アノマリー生成器
                                  ↓
                         対象時刻の推定偏差1枚
                                  ↓ 基準SSTを加算
                            復元SST 1枚
                                  ↓ 学習時のみ
               全体識別器：JCOPEの毎時SSTと生成画像を識別
```

- 入力時刻は対象時刻の48時間前から対象時刻まで、6時間間隔の9枚です。**この平均は週平均ではありません。**
- 元の9枚をそれぞれ補間するのではなく、平均後の1枚だけを補間します。
- 有効な時刻だけを平均し、9時刻すべてで欠損した位置を最近傍の有効な平均値で埋めます。入力全体に有効観測がなければエラーにします。
- 新方式では追加の人工雲や9時刻共通の雲マスクを適用しません。
- マスクは1が有効、0が欠損です。SST入力は0～35℃を−1～1へ写像し、欠損は0とマスクで表現します。偏差は±5℃を±1へ写像し、範囲外はクリップします。

### 生成器

学習時の入力はSSTとマスクがそれぞれ`[B,1,9,256,256]`、基準SSTが`[B,1,1,256,256]`、出力偏差が`[B,1,256,256]`です。

偏差とマスクを1×1×1のConv3dで2→1チャネルへ変換し、9時刻を2次元ネットワークの9チャネルとして扱います。

| 部分 | 構成 |
|---|---|
| エンコーダ | 出力チャネル32→64→64→128→128→256。3回のstride 2で空間サイズを1/8へ |
| 拡張畳み込み | 256チャネル、dilation 2・4・8・16 |
| デコーダ | 畳み込み各2層で128→64→32→16チャネル。途中に3回のバイリニア2倍拡大 |
| 最終出力 | 3×3畳み込みで1チャネル、−1～1にクリップ |
| 活性化・境界 | 主にELU、エンコーダ最終層と出力層は線形。反射パディング |

生成器は平均推定・アノマリーで共通の層構成を持ちますが、別の重みです。新方式では平均推定生成器は学習・使用しません。

### 識別器と損失

新設定では全体識別器のみを使用します。5×5・stride 2の畳み込み6層（64→128→256→256→256→512）と4×4の最終層で、SSTパッチ1枚から1値のlogitを出します。中間層はLeakyReLU、全畳み込みにSpectral Normalizationを使用します。

- 再構成損失：観測画素だけの画像L2ノルムをバッチ平均。画素MSEではありません。
- Gの敵対的損失：`mean(log(1 − D(fake)))`。
- Dの損失：`−mean(log D(real)) − mean(log(1 − D(fake)))`。
- Gの合計：`10 × 再構成損失 + 0.1 × 敵対的損失`。
- 実装はlogitと`logsigmoid`を使用します。Gの敵対的損失が負になることは異常ではありません。
- JCOPEは画素単位で一致する教師ではなく、独立に抽出した実画像です。アノマリー段階の識別器には偏差ではなく**復元SST**を渡します。

局所PatchGANと`physical_alpha`に対応する旧実験コードは残っていますが、同梱の新設定では使用しません。古い設定に`physical_alpha`が残るとλより優先されるため注意してください。

## フォルダ構成

```text
.
├── main.py                         # 前処理・学習・復元の実行管理
├── config*.yaml                    # 方式別の設定
├── requirements.txt
├── data_tools/                     # 生データの取得・検査
│   ├── download_himawari_sst.py     # ひまわりFTP取得
│   ├── check_himawari_download.py   # 取得状況・ファイル確認
│   └── check_jcope_download.py      # JCOPEの読み出し確認
├── src/
│   ├── preprocessing/
│   │   ├── Himawari_preprocessing.py # 全域SST・マスク保存
│   │   ├── JCOPE_preprocessing.py    # 毎時JCOPEを衛星格子へバイリニア補間
│   │   ├── hourly_assimilation.py    # 毎時・週平均の実画像プール作成
│   │   ├── full_domain_input.py      # 指定時刻までの全域9枚を読む
│   │   ├── pipeline.py              # 前処理の統合入口
│   │   ├── sampling.py              # 学習パッチの索引作成
│   │   ├── common.py                # NPY・JSONの入出力
│   │   └── interpolation.py         # JCOPE・旧GPV共通の格子補間
│   ├── datasets/                   # 現行の統合Dataset
│   │   └── unified_dataset.py      # パッチ読み出し・独立JCOPE抽出
│   ├── models/
│   │   ├── generator.py            # アノマリー生成器・共通層
│   │   ├── discriminator.py        # 全体識別器
│   │   ├── temporal_baseline.py     # 9時刻平均・最近傍補間・進捗表示
│   │   └── blocks.py               # 畳み込み・ELUなど
│   ├── losses/                     # 再構成・敵対的損失
│   ├── train/                      # train_anomaly.py
│   ├── infer/                      # reconstruct.py / full_domain.py
│   └── utils/                      # 設定・正規化・チェックポイント
├── visualize/                      # 画像・ヒストグラム・損失曲線・評価補助
├── tests/                          # 現方式・共通機能・全域拡張の自動テスト
├── old_network/                    # 旧実装の保管先
│   ├── old_tests/                  # 旧方式専用の自動テスト（11ファイル）
│   ├── old_src/                    # 旧平均推定器・学習、局所PatchGAN、旧ローダー・GPV
│   ├── old_preprocessing/          # 旧olds/の前処理・固定パッチローダー
│   └── old_visualize/              # 旧フレーム表示・GPV確認
├── pytest.ini                      # 通常のテスト対象をtests/に限定
├── docs/                           # 設計・実験履歴。旧方式の説明も含む
├── data/                           # ローカルデータ用。サーバーは外部パスを指定
└── outputs/                        # 実験設定・ログ・重み・復元結果
```

## データと保存先

サーバーで使用しているパスの例です。パス名だけでディスクは決まりません。保存前に`df -h /data2/itoh/datas`などで実際のマウントと空き容量を確認してください。

| 保存先 | 内容 |
|---|---|
| `/data2/itoh/himawari/data_raw` | ひまわりの元NetCDF |
| `/data2/itoh/JCOPE-T` | JCOPEの元NetCDF |
| `/data2/itoh/datas/unified_sst` | 全域ひまわりSST・マスク・索引 |
| `/data2/itoh/datas/JCOPE-T_aligned` | 衛星格子に合わせた毎時JCOPE |
| `/data2/itoh/datas/JCOPE-T_physical_pool` | JCOPEの毎時・週平均とパッチ索引 |
| `/workspace/sst-inpainting-code/outputs` | 学習・復元結果 |

`unified_sst`は256×256パッチだけを保存する形式ではありません。

```text
unified_sst/
├── dataset.json              # 全域フレームと学習時刻・位置・履歴の索引
├── run.json                  # 前処理の完了状態・設定
├── lat.npy / lon.npy         # 共通格子
└── himawari/YYYYMMDDHHMMSS/
    ├── sst.npy               # 全域の℃。無効画素はNaN
    ├── valid_mask.npy        # 1=有効観測
    ├── cloud_mask.npy        # 1=品質判定後の海上欠損
    ├── land_mask.npy         # 1=陸
    └── metadata.json
```

`cloud_mask`は独立した雲分類モデルの出力ではありません。品質判定で除外された海上画素も含みます。学習時に索引の位置でパッチを切り出します。

## 環境準備

Python 3.10のサーバー環境で運用しています。GPU学習には環境に対応したPyTorchが必要です。

```bash
python3 -m pip install -r requirements.txt
```

`eccodes`は旧GPVのGRIB処理用です。ひまわり・JCOPEのみの前処理ではGRIBを読みません。

## 前処理

前処理済みデータがある場合は再実行不要です。以下は新しい保存先に作成する場合の例です。

```bash
python3 -m src.preprocessing.pipeline \
  --config config_temporal_mean_patch.yaml \
  --himawari-input /data2/itoh/himawari/data_raw \
  --output /data2/itoh/datas/unified_sst \
  --bounds 17 50 117 150
```

JCOPEを衛星の緯度・経度格子に合わせ、学習用プールを作ります。「1km→2km」という倍率だけでなく、座標を一致させる処理です。

```bash
python3 -m src.preprocessing.JCOPE_preprocessing \
  --input /data2/itoh/JCOPE-T \
  --satellite-root /data2/itoh/datas/unified_sst \
  --output /data2/itoh/datas/JCOPE-T_aligned \
  --start 2024-08-01 --end 2025-09-30

python3 -m src.preprocessing.hourly_assimilation \
  --source /data2/itoh/datas/JCOPE-T_aligned \
  --satellite-root /data2/itoh/datas/unified_sst \
  --output /data2/itoh/datas/JCOPE-T_physical_pool
```

新方式のアノマリー学習は毎時プールを使用します。現行のプール作成処理は互換性のため週平均も作成し、配列を複製するため保存容量に注意してください。

## パッチ方式の学習（現在の確認経路）

すべてリポジトリ直下で実行します。`--run-dir`は毎回、新規または空のフォルダを指定してください。

### 1バッチの動作確認

```bash
python3 main.py \
  --config config_temporal_mean_patch.yaml \
  --data-root /data2/itoh/datas/unified_sst \
  --assimilation-root /data2/itoh/datas/JCOPE-T_physical_pool \
  --run-dir outputs/temporal_mean_patch_smoke_001 \
  --start-at anomaly --stop-after anomaly --smoke
```

`--smoke`は1エポック分の全件学習ではなく、バッチサイズ1・1更新の動作確認です。

### 10エポック学習

```bash
mkdir -p logs
nohup python3 -u main.py --config config_temporal_mean_patch.yaml --data-root /data2/itoh/datas/unified_sst --assimilation-root /data2/itoh/datas/JCOPE-T_physical_pool --run-dir outputs/training_temporal_mean_patch_epoch10_001 --start-at anomaly --stop-after anomaly --epochs 10 --batch-size 32 --num-workers 0 > logs/training_temporal_mean_patch_epoch10_001.log 2>&1 < /dev/null &
echo "学習PID: $!"
```

設定された学習対象月は2025年・2026年それぞれの4～6月です。対象時刻を月で選び、入力履歴は前月に及ぶ場合があります。JCOPEの実画像は独立抽出であり、衛星と同期間であることを要求しません。

### 進捗確認

```bash
tail -f logs/training_temporal_mean_patch_epoch10_001.log
pgrep -af 'main.py|src.train.train_anomaly'
nvidia-smi
```

`training.baseline_log_interval`で平均・補間ログの間隔を設定します。1なら毎バッチ、100なら各エポックの最初と100バッチごと、0なら非表示です。パッチ方式の学習で平均の開始・完了、最近傍補間の開始・完了、処理時間、補間画素数、最大補間距離を出します。平均の時間にはCPUへの転送を含みます。

`samples=32`は32サンプルの意味です。各サンプルの9枚を独立に平均し、32枚の基準画像を作ります。32サンプルを混ぜて平均するわけではありません。

## パッチ復元

学習後、例えば前回保存した正規化済み入力NPZを再利用して同じ地点を復元します。入力NPZには`sst_volume`、`mask_volume`、互換性のため`monthly_average`、`monthly_mask`が必要です。新方式では月平均は生成器へ使用しません。

```bash
python3 main.py \
  --config outputs/training_temporal_mean_patch_epoch10_001/config.yaml \
  --run-dir outputs/temporal_mean_patch_preview_001 \
  --start-at reconstruct --stop-after reconstruct \
  --anomaly-checkpoint outputs/training_temporal_mean_patch_epoch10_001/checkpoints/anomaly/latest.pth \
  --inference-input outputs/training_epoch10_preview_001/outputs/preview_input.npz
```

以前の入力ファイルが存在し、正規化・時刻・位置が比較条件に一致していることが前提です。平均推定モデルのチェックポイントは不要です。

```text
outputs/実験名/
├── config.yaml
├── run.json / timings.csv
├── logs/anomaly.log
├── checkpoints/anomaly/latest.pth
└── outputs/reconstruction.npz       # 復元を実行した実験のみ
```

パッチ復元NPZの`pred_weekly`は互換キー名で、新方式では「9時刻の基準SST」を意味します。`pred_weekly`・`pred_sst`は正規化SST、`pred_anomaly`は偏差単位値です。℃換算はそれぞれ`(x+1)*17.5`、偏差は`x*5`です（設定0～35℃・偏差5℃の場合）。追加の`baseline`も正規化値です。

既存の`visualize/visualize_epochsmoke.py`には週平均という旧表示が残っています。また、旧`preview_input.json`と再作成した`dataset.json`のサンプル番号が一致しないと追加可視化で停止する場合があります。表示名や対応確認を省略して精度を判断しないでください。

## 全域方式（実装済み・現在は後回し）

`config_temporal_mean.yaml`の`baseline_scope: full_domain`を使います。平均・補間を全域で行った後、学習ではパッチに切り出します。**現行Datasetはサンプルごとに全域9枚を再処理するためCPU負荷が高く、基準画像の事前保存・再利用は未実装です。**

基準画像だけの確認は学習済み重みなしで実行できます。

```bash
python3 -m src.infer.full_domain \
  --config config_temporal_mean.yaml \
  --data-root /data2/itoh/datas/unified_sst \
  --target-time 2025-04-30T00:00:00 \
  --output outputs/temporal_mean_full_check_001 --baseline-only
```

全域復元は同じ全域基準方式で学習した`--anomaly-checkpoint`を指定し、`--baseline-only`を外します。パッチ基準の重みを同じ方式とみなして使用しません。全域生成器入力は8の倍数へ反射パディングし、出力を元サイズへ切り戻します。1650×1650の場合は1656×1656へ拡張します。実データでのGPUメモリ使用量は未確認です。

出力は`baseline_sst.npy`、`observed_sst.npy`、`observation_count.npy`、`interpolated_mask.npy`、`distance_pixels.npy`、`ocean_mask.npy`、`lat.npy`、`lon.npy`、`metadata.json`です。復元時は`pred_anomaly.npy`と`reconstructed_sst.npy`も保存します。**全域出力の水温・偏差は℃**で、陸域はNaNです。

## 制約と評価上の注意

- 旧来の月平均・週平均に基づくサンプル選択条件と、ローダー内の平均計算が残っています。新方式専用の索引再設計は未実施です。
- パッチ方式はパッチ外の観測を補間に利用できません。現在は全海域の学習パッチを索引で選択し、補間関数へ海陸マスクを渡していません。全域方式は陸域を除外しますが、最近傍距離は海岸線を迂回しません。
- 新方式は人工雲を追加しません。観測画素の再構成誤差は、本来の雲下の復元精度ではありません。
- 学習／検証／テストの自動分割と独立検証はメイン処理に組み込まれていません。`visualize/`の評価補助だけで独立評価済みとはなりません。
- 月や日時の近いサンプルには入力履歴の重複があります。評価分割は履歴・基準画像の作成期間も考慮する必要があります。
- データ・損失・基準画像の方式を変更した場合は再学習が必要です。生成器を読み込めることと、比較条件が一致することは別です。
- 過去の`docs/`には平均推定やGPV、局所識別器など別実験の説明があります。現在の実行条件は保存済み設定とコードを確認してください。

## テスト

小規模な合成データで平均、補間、マスク、勾配、学習・推論の経路を検証します。実データの復元品質を保証するテストではありません。

```bash
OMP_NUM_THREADS=1 python3 -m pytest -q tests/test_temporal_baseline.py tests/test_train_anomaly.py tests/test_full_domain_temporal.py tests/test_main_pipeline.py
```

## 参考と実装の位置付け

参考論文：Hirahara et al., *Cloud-Free Sea-Surface-Temperature Image Reconstruction From Anomaly Inpainting Network*, IEEE TGRS, DOI: [10.1109/TGRS.2021.3111649](https://doi.org/10.1109/TGRS.2021.3111649)。

生成器・全体識別器は論文の表I～IIIを参考にしています。現在の観測9時刻平均＋最近傍補間、追加人工雲を使用しない学習、データ期間・データ製品は原著の設定とは異なります。旧方式や変更履歴は`docs/paper_revision.md`、`docs/hirahara_global_gan.md`を参照してください。

### 現行テストと旧方式テストの分離

通常の `python3 -m pytest -q` は `pytest.ini` により `tests/` のみ実行します。
`tests/` は最近傍基準のアノマリー学習、共通ネットワーク・損失、JCOPE、取得データの前処理、可視化、実行管理を対象とします。
全域方式は新方式の拡張なので `test_full_domain_temporal.py` もここに残しています。
互換性の拒否チェックや実行管理の旧経路確認は、現行コードの安全性を確かめるため一部残しています。

`old_network/old_tests/` には旧形式ローダー・旧前処理・平均推定学習・追加人工雲・局所PatchGANのテストを保存しています。
旧実装の本体は `old_network/old_src/`、従来の `olds/` は `old_network/old_preprocessing/` に移動しました。
旧可視化は `old_network/old_visualize/` にあります。詳細は [旧実装の構成](old_network/README.md) を参照してください。

新旧共通の畳み込み層・損失・実行管理・推論処理は `src/` に残しています。
旧設定を実行する互換分岐と旧モデル名の遅延読み込み窓口も残しているため、アーカイブは単独実行用の独立プロジェクトではありません。
現在の設定ファイル、学習済み重み、入力データは移動していません。

```bash
# 現方式と共通機能
OMP_NUM_THREADS=1 python3 -m pytest -q
# 旧方式を明示的に検査
OMP_NUM_THREADS=1 python3 -m pytest -q old_network/old_tests
# 両方を検査
OMP_NUM_THREADS=1 python3 -m pytest -q tests old_network/old_tests
```

### RAFTの公式コード

公式リポジトリ https://github.com/princeton-vl/RAFT のコードを
`third_party/RAFT/` に通常のフォルダとして取り込んでいます。
取得元のコミットは `2888e15a51fa41140771d3f498ed8023cff098d1` です。
公式ソースコードとBSD 3-Clauseのライセンス・著作権表示を保持しています。

RAFTのファイルも研究リポジトリで一緒に管理するため、コミット・プッシュ後は
サーバーで通常の `git pull` を行えば取得できます。サブモジュールの初期化は不要です。
今後RAFTを変更する場合も、研究コードと同じリポジトリに変更履歴が残ります。

FlyingChairs専用の固定重みを使い、アノマリーの隣接時刻フローと有効マスクを直接結合する経路を追加しました。
既存のRAFTなし設定はそのまま使用できます。新方式は `config_temporal_mean_raft.yaml` で選択します。
公式コードにはパッケージ読み込み用のインポート分岐だけを追加し、元のネットワーク構造を保持しています。

重みはGit管理対象外です。サーバーでは `python3 -m data_tools.download_raft_weights` で取得してください。
学習・復元・可視化の手順と設計上の注意点は [RAFT導入](docs/RAFT導入.md) を参照してください。

追加した主なファイル：

- `src/models/raft_features.py`：固定RAFT・偏差入力変換・フロー有効マスク。
- `config_temporal_mean_raft.yaml`：RAFT付きの学習設定。
- `data_tools/download_raft_weights.py`：公式FlyingChairs重みの取得・ハッシュ検査。
- `visualize/visualize_raft.py`：隣接8組の偏差・移動量・有効マスクの確認。
- `tests/test_raft_features.py`：方向・マスク・勾配・重み固定・復元の検査。

### JCOPEでのフロー補完の検証

Xuらの公式DFC-Netを取り込み、RAFTの隣接フローを補完して水温を運ぶ検証を追加しました。GAN学習とは独立しています。依存関係、公式重みの取得、実行コマンド、原論文との差分は [JCOPEフロー補完検証](docs/JCOPEフロー補完検証.md) を参照してください。既定は公開配布を確認できた2段階であり、3段階の完全再現ではありません。

### フラミンゴ動画でのRAFT＋DFC接続確認

自然動画でも接続を確認するため、DAVISのフラミンゴ全80フレームを使う `visualize/validate_flamingo_dfc.py` を追加しました。欠損画像、RAFTだけの背景輸送、DFC補完後の背景輸送を比較します。実行方法と限界は [フラミンゴ検証](docs/フラミンゴ検証.md) を参照してください。鳥の背後の正解は不明なため、充填率を復元精度とは扱いません。

### 本学習と精度評価

従来の6か月・10エポックは「実装確認学習」、2025年1〜12月・20エポックを「本学習」と呼びます。2026年1〜9月は評価用です。RAFTなしの現在の基準モデルは `config_main_training.yaml` で設定します。期間分割、評価の範囲、サーバーでのコマンドは [本学習と期間別評価](docs/本学習と期間別評価.md) を参照してください。

### 第2段階フローGANの最小確認

第1段階を固定したまま、補正後SSTのフロー分布をJCOPE由来の分布へ近づける独立した後段を追加しました。`main.py` の既存学習は変更しません。事前計算、勾配到達検査、処理時間を含むsmokeの手順は [第2段階フローGAN](docs/README_FLOW_GAN_STAGE2.md) を参照してください。最小版はバッチ1・陸なし256パッチで、精度評価ではなく接続確認を目的とします。

### 第2段階の10エポック実装確認

`python3 -u -m src.train.run_flow_gan_check` で、2025年・2026年各4〜6月から月128サンプルを上限に事前計算し、後段だけを10エポック学習します。1エポックは採用サンプルの全件一巡です。フロー敵対的損失に中間特徴の統計マッチングを追加し、比較モードと再開にも対応します。設定・出力・評価上の区別は [10エポック実装確認](docs/README_FLOW_GAN_CHECK_TRAINING.md) を参照してください。
