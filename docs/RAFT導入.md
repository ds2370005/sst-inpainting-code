# アノマリー時系列へのRAFT追加

## 現在の構成

1. 各時刻の実観測マスクで9枚のSSTを平均する。
2. 平均後も欠損する画素だけを最近傍補間し、共通の基準SSTを作る。
3. 各時刻のSSTから共通基準を引き、偏差9枚を作る。
4. 偏差の隣接8組を固定RAFTに渡す。
5. 偏差・観測マスク・横移動・縦移動・フロー有効マスクを直接結合する。
6. `1×1×1`畳み込みで5種類を各時刻1チャネルにまとめ、既存の生成器へ渡す。
7. 推定偏差を基準SSTへ足し、復元SSTを識別器に渡す。実画像は従来のJCOPE。

損失関数・全体識別器・人工雲を追加しない方式は維持する。
RAFTを無効にした既存設定では従来の2→1入力と従来の重みを使える。
RAFT付き生成器は5→1入力なので、旧チェックポイントをそのまま読み込めない。

## 事前学習済み重み

使用するのは原著の通常版RAFTと公式配布の `models/raft-chairs.pth`。
FlyingChairsのみの学習段階であり、FlyingThings3D・Sintel・KITTIで追加学習した重みや
TorchvisionのC_T重みへは置き換えない。

- 取得元コード：https://github.com/princeton-vl/RAFT
- 取得元コミット：`2888e15a51fa41140771d3f498ed8023cff098d1`
- 学習段階の定義：https://github.com/princeton-vl/RAFT/blob/master/train_standard.sh
- 配布アーカイブ：https://dl.dropboxusercontent.com/s/4j4z58wuv8o0mfz/models.zip
- 重みのSHA-256：`c6c75465cf995d137f89ca2e2d08594ed390befbb8859f7f65c48bcc8feb0fd7`

初期化時にハッシュと全パラメータの形状を検査する。別重みや未学習乱数への自動フォールバックはしない。
RAFTは評価モード・勾配なしで使用し、最適化器の対象から除外する。
RAFTの重みと正規化統計は実験チェックポイントにも保存するため、復元時は外部重みの再取得が不要。
復元には公式コード自体は必要。モデル形式とフロー反復数・尺度・時間間隔の一致も検査する。

公式コードの変更は `core/raft.py` と `core/corr.py` のインポート分岐のみ。
研究コードからパッケージとして読み込めるようにし、公式の直接実行経路も保持した。
ライセンス・著作権表示を保持している。Torchvisionや追加CUDA拡張はこの経路では使わない。

## 入出力と欠損

| データ | 形状 | 意味 |
| --- | --- | --- |
| 偏差・観測マスク | 各[B,1,9,H,W] | 時刻は古い順。共通の偏差幅で正規化 |
| フロー追加特徴 | [B,3,9,H,W] | 横移動・縦移動・観測可能性マスク |
| 生成器への結合入力 | [B,5,9,H,W] | 5→1畳み込みの直前 |
| 推定偏差 | [B,1,H,W] | 対象時刻の偏差 |

現在は256×256パッチ、9時刻に対応する。全域でのRAFTはメモリ負荷が大きいため、この設定では拒否する。
入力の時間間隔は設定値を使用する。既定は6時間、9枚の期間は48時間であり、週平均とは異なる。

- 偏差は既存と同じ `anomaly_range=5℃` を±1に対応させ、範囲外をクリップする。
- 時刻ごとの最小・最大値による正規化は行わない。
- 1チャネル偏差を3回複製する。色付きSST画像や疑似カラーは入力しない。
- 原著RAFTは内部で0～255を−1～1へ変換するため、入口では正規化偏差を0～255へ戻す。
- 欠損偏差は0（基準SSTとの差が0）で埋めるが、実観測マスクは変更しない。
- t0→t1からt7→t8の前向きフローを、移動元のt0～t7の座標に配置する。
- t8には次画像がないため、移動量・有効マスクとも0。
- 横は画像の右向き、縦は画像の行番号が増える向きが正。地理的な東西南北とは座標配列を確認して対応させる。
- 移動元が観測済み、推定移動先が範囲内かつ補間に必要な観測が有効、フローが有限値の場合だけ採用する。
- 全欠損画像を含むペアは推定をスキップする。無効移動量は0とし、有効なゼロ移動とはマスクで区別する。
- 横・縦移動は32画素で割って生成器へ渡す。32は特徴の尺度として設けた実装上の初期値で、論文の値や移動量の上限ではない。

フロー有効マスクは今回追加した観測可能性の判定であり、RAFT論文の標準出力でも精度保証でもない。
前後方向整合性による信頼度判定はまだ追加していない。
欠損埋めの境界や共通基準画像の空間分布がフローに影響し得る。
得られるのは偏差模様の画像上の移動であり、そのまま海流速度とは解釈しない。

## サーバーでの実行

プロジェクト直下で実行する。ローカルに取得した重みは約21MBで、`.pth` はGit管理対象外。
ソースコードを同期しただけではサーバーに重みは届かないため、最初に以下を実行する。

```bash
cd /workspace/sst-inpainting-code
python3 -m data_tools.download_raft_weights
```

通信できない場合はローカルの `weights/raft/raft-chairs.pth` を同じ場所へ転送する。
ダウンロードコマンドは配置済みファイルのハッシュ検証にも使える。

まず最小の動作確認：

```bash
python3 main.py \
  --config config_temporal_mean_raft.yaml \
  --data-root /data2/itoh/datas/unified_sst \
  --assimilation-root /data2/itoh/datas/JCOPE-T_physical_pool \
  --run-dir outputs/temporal_mean_raft_smoke_001 \
  --start-at anomaly --stop-after anomaly --smoke
```

10エポックの学習：

```bash
python3 main.py \
  --config config_temporal_mean_raft.yaml \
  --data-root /data2/itoh/datas/unified_sst \
  --assimilation-root /data2/itoh/datas/JCOPE-T_physical_pool \
  --run-dir outputs/training_temporal_mean_raft_epoch10_001 \
  --start-at anomaly --stop-after anomaly \
  --epochs 10 --batch-size 32 --num-workers 0
```

RAFTは学習バッチ内の画像ペアを1組ずつGPUで推定する。
`pair_batch_size`はRAFTの同時実行ペア数で、GANの`batch_size`とは別。
初回と`baseline_log_interval`ごとにRAFT＋生成器の順伝播の開始・終了時間を表示する。
現時点ではフロー事前計算やキャッシュを使わず、各エポックで再計算する。
従来と同じ学習時間とは限らないため、スモーク後に1エポックの時間とGPUメモリを測る。

## 前回と同じ入力で復元する

```bash
python3 -m src.infer.reconstruct \
  --config outputs/training_temporal_mean_raft_epoch10_001/config.yaml \
  --anomaly-checkpoint outputs/training_temporal_mean_raft_epoch10_001/checkpoints/anomaly/latest.pth \
  --input outputs/training_epoch10_preview_001/outputs/preview_input.npz \
  --output outputs/temporal_mean_raft_preview_001/reconstruction.npz \
  --device cuda
```

入力パスは実在する前回のプレビューに合わせる。元データの前処理をやり直す必要はない。
復元NPZには従来のSST出力に加え、画素単位の`flow_pixels`、`flow_valid_mask`、方向・時間間隔・入力指紋を保存する。

## フローの可視化

学習前に、前回と同じ9時刻パッチでRAFTだけを確認できる。

```bash
python3 -m visualize.visualize_raft \
  --config config_temporal_mean_raft.yaml \
  --input outputs/training_epoch10_preview_001/outputs/preview_input.npz \
  --output outputs/raft_input_check_001 \
  --device cuda
```

`--reconstruction outputs/temporal_mean_raft_preview_001/reconstruction.npz` を追加すると、再推定せず保存済みフローを描画する。
その場合は復元時と同じ入力であることを指紋で検査する。
先頭1サンプルの偏差2枚・移動矢印・有効マスクを8組分表示し、数値NPZと統計JSONも保存する。

## 比較実験

同一条件のRAFTなしモデルと比較する。追加特徴が改善に寄与したかは、実SSTで別途評価が必要。
時系列の重複による学習・評価間の漏洩を避ける。
評価用に観測値を隠す場合は、その値を基準画像やRAFT入力にも使わない。

テストは `python3 -m pytest -q tests/test_raft_features.py`。
公式重みが配置済みなら通信なしの実RAFT推論テストも実行する。未配置ならその1件はスキップする。

## JCOPEで雲と時間差の影響を切り分ける

`visualize/visualize_raft_jcope_check.py` は、同一画像、既知移動の雲なし・雲あり、実際の6時間差の雲なし・雲ありの計5条件を診断します。学習は行いません。

```bash
cd /workspace/sst-inpainting-code
python3 -m visualize.visualize_raft_jcope_check \
  --input /data2/itoh/datas/JCOPE-T_aligned \
  --cloud-input /workspace/sst-inpainting-code/outputs/training_epoch10_preview_001/outputs/preview_input.npz \
  --output /workspace/sst-inpainting-code/outputs/raft_jcope_cloud_6h_001 \
  --hours 6 --seed 42 --device cuda
```

- 同じJCOPE位置を両時刻で使用します。既定では両時刻とも有効な256角の窓を自動選択します。前回と同じ位置を厳密に指定する場合は、前回の `statistics.json` の `origin` を `--origin 行 列` に指定してください。
- `--frame-index` の時刻から正確に6時間後を日時で検索します。欠損している場合は終了し、別時刻へ勝手に置換しません。
- `--cloud-input` の `mask_volume` から、異なる部分欠損マスク2枚を固定シードで抽出します。マスクの1は観測、0は欠損です。観測マスク由来なので雲以外の欠損も含み得ます。全欠損・全有効マスクは抽出対象外です。
- 2条件の雲あり実験には同じ2枚のマスクを使用します。画像間では異なるマスクを使います。欠損部のRAFT入力は0〜255の中央値127.5です。
- 評価用の共通領域マスクは使用しません。既知移動は人工雲で隠した画素も評価します。ただし正解の移動先が画像外になる端は除きます。追加の端の除外は既定で0画素です。3列目は移動元SSTを背景に全域の矢印を表示します。
- 実時間差では前向きフローで第2画像を第1画像の位置へ対応づけ、水温の絶対差を比較します。往復フローの和の大きさも保存します。人工雲で隠す前のJCOPEを参照し、各条件で移動先が画像内の画素を集計します。共通画素への制限はしないため、条件間で集計範囲が異なる場合があります。採用率も確認してください。実時間差の値は正解フローに対する精度ではありません。
- 出力は `raft_jcope_check.png`、全入力・マスク・フローを含む `raft_jcope_check.npz`、設定・時刻・マスク番号・評価値を記録する `statistics.json` です。空の出力先を指定してください。
- 入力は生の水温で固定0〜35℃の範囲を使用します。偏差化は行いません。1組だけで結論を出さず、位置・時刻・シードを変えて確認してください。

## 9時刻から水温を運ぶ検証

`visualize/validate_jcope_transport.py` は開始時刻から6時間間隔で9枚を取得し、最後の時刻の人工雲内を評価します。これはGANに追加する候補SSTの有効性を調べる独立した診断です。

```bash
python3 -m visualize.validate_jcope_transport \
  --input /data2/itoh/datas/JCOPE-T_aligned \
  --cloud-input /workspace/sst-inpainting-code/outputs/training_epoch10_preview_001/outputs/preview_input.npz \
  --output /workspace/sst-inpainting-code/outputs/jcope_transport_001 \
  --device cuda
```

- マスクはプレビューの9枚の時系列順を保持します。複数サンプルの場合のみシードで1組を選びます。
- 基準は観測値だけの9枚平均＋最近傍補間です。RAFT用の各時刻画像の欠損をこの基準で埋めます。人工雲で隠した正解は入力に使いません。
- 初期実験では隣接8組を合成せず、対象時刻と各過去時刻の直接往復フローを推定します。48時間離れた対応が難しい可能性もあるため、各候補とフローをNPZに残します。
- 対象格子から過去の観測SSTを参照し、元の観測が有効で、往復誤差が `--fb-threshold`（既定1画素）以下の候補だけ採用します。対象時刻の雲内も候補を作れます。この閾値は診断用であり論文の推奨値・精度保証ではありません。
- 候補を等重みで平均し、候補のない画素は基準で補います。補完された値を元の観測値として運ぶことはしません。
- JSONでは対象の全欠損画素で基準と補完結果を比較し、候補が得られた共通画素でも基準と候補を比較します。RMSE・MAE・バイアス（℃）、候補カバー率を確認します。
- `transport.png` は正解、観測、基準、輸送候補、基準で補った輸送結果、候補数、雲内の基準誤差・輸送結果誤差です。候補図の灰色は候補なしを意味します。
- 平均で埋めた共通模様が見かけのゼロ移動を誘発し得ます。往復整合性だけで正しいとは判定できません。地点・時期を変えて評価し、閾値の調整に使うデータと最終評価データを分けてください。
