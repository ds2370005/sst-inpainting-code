# 第2段階フローGAN：最小構成

複数月・複数地点での10エポック学習は、[専用の実装確認手順](README_FLOW_GAN_CHECK_TRAINING.md)を使用してください。このページの単一サンプルsmokeとは別の入口です。

## 1コマンドで事前計算からsmokeまで実行

プロジェクト直下で次の1コマンドを実行できます。

```bash
python3 -u -m src.train.smoke_flow_gan
```

既定の入力は `/data2/itoh/datas/unified_sst` と `/data2/itoh/datas/JCOPE-T_aligned`、第1段階重みはプロジェクト内の `outputs/main_training_baseline_epoch20_001/checkpoints/anomaly/latest.pth` です。違う場合は `--data-root`、`--simulation-root`、`--base-checkpoint` で指定してください。公式RAFT重みが未取得の場合は自動ダウンロードせずエラーにします。

次の順番で実行します。

1. 2025年の範囲内で11時刻の衛星履歴・JCOPEの6時間ペアがそろう日時を探します。11枚すべてで陸なし、対象に観測と欠損が共存し、3つの9時刻窓すべてにNN補間の元となる観測がある256パッチを選びます。
2. JCOPEのReal特徴量を作成します。
3. ひまわり11枚を切り出します。
4. 固定した第1段階の3枚の出力と補正前フローを作成します。
5. 第2段階の1更新smokeと可視化を実行します。

日時未指定時は最初の適合日時、その中で対象観測率が50%に最も近いパッチを決定論的に選択します。精度評価の代表標本ではありません。前回と同じ日時・地点に固定する場合は `--target-time YYYY-MM-DDTHH:MM:SS --row 行番号 --col 列番号` を指定します。指定条件を満たさない場合は別地点へ黙って変更せず停止します。

- 事前計算先：`/data2/itoh/datas/flow_gan_pipeline_smoke_001/`
- 実行結果：プロジェクト内の `outputs/flow_gan_pipeline_smoke_001/`
- 全段階の合否・選択位置・所要時間：`pipeline.json`
- 段階別ログ：`logs/01_real.log` ～ `logs/04_smoke.log`
- 勾配・重み固定検査：`smoke/report.json`
- 可視化：`smoke/epoch_001.png`

子プロセスを段階ごとに終了し、前段のGPUメモリを次段へ持ち越しません。途中の失敗で後続処理を停止し、`pipeline.json` に失敗を記録します。既存フォルダは上書きしません。再実行時は、例えば以下のように保存先を変更してください。

```bash
python3 -u -m src.train.smoke_flow_gan \
  --run-dir outputs/flow_gan_pipeline_smoke_002 \
  --cache-dir /data2/itoh/datas/flow_gan_pipeline_smoke_002
```

反復数は `--iterations`（既定4）、デバイスは `--device`（既定cuda）で一括指定します。手動で段階別に実行したい場合は、以下の説明を参照してください。

## 目的と範囲

第1段階（過去9時刻の観測平均＋最近傍補間＋既存アノマリーGAN）は変更しません。既存チェックポイントを固定して前・対象・後の3枚を生成します。新規コードは `src/train/train_stage2.py` に分離しており、既存の `main.py` の動作は変えません。

これは **フロー損失が補正CNNへ作用するか、実際の時間がどれくらいかを確認する最小版**です。バッチサイズ1、256×256、陸なし海上パッチ、時間間隔6時間、固定FlyingChairs RAFTに限定します。RAFTのSST向け事前学習、DFC、全域補正、SST識別器、フローTV、発散・渦度は含みません。出力は同じ格子であり超解像ではありません。

## 入出力と学習

1. ひまわりの11枚（対象の54時間前〜6時間後）を読みます。3つの過去9枚窓を既存の第1段階へ渡し、対象の6時間前・対象・6時間後を復元します。未来1枚を用いるオフライン方式です。
2. 復元3枚と、前→対象・対象→後のフロー特徴を事前保存します。
復元3枚と前後2組のフロー特徴6chをCNNへ入力します。補正案から9×9の局所平均を引き、tanhで±2℃に制限してゲートを掛け、第1段階の対象画像に加算します。対象→後の補正前フローを識別器に通し、sigmoid(−logit)をバイリニア拡大した値がゲートです。前→対象は前時刻の座標なのでゲートに直接平均しません。ゲート計算は勾配を止め、補正後のフロー損失は固定RAFTを通じてCNNに伝えます。識別器の学習初期はゲートも未学習です。rec_onlyではゲートを1とします。
4. 学習時は2ペアのどちらかを乱数で選びます。中央画像だけを補正し、隣接画像は固定したままRAFTを再計算します。
5. Flow PatchGANはJCOPE由来の特徴をReal、補正後SST由来の特徴をFakeとして識別します。RefinerはReal判定を増やすよう学習します。
6. RAFTパラメータは固定・評価モードですが、補正画像への勾配は保持します。識別器更新時だけFakeをdetachし、生成器更新時は識別器の重みを固定して入力への勾配を保持します。

初期係数（論文値ではなく検査用仮設定）は次のとおりです。

| 損失 | 計算対象 | 係数 |
|---|---|---:|
| 観測再構成L1 | 補正後のSSTと対象観測値 | 1 |
| フロー敵対的損失 | 補正後フローの識別logits。生成器はsoftplus(-logits) | 0.1 |
| 補正量二乗 | CNNの温度補正量 | 0.01 |

観測マスクは再構成損失の対象を指定し、補正範囲はパッチ全域です。雲内部には直接の正解水温を与えていません。自然雲内部での精度改善はこのsmokeでは証明できません。人工雲も追加しません。

## 事前計算する特徴量

`[u, v, sqrt(u²+v²+1e-8)] / 32` の3chです。uは右向き、vは画像行が増える向きで、移動量の単位は画素/6時間です。32は共通スケールです。RGBカラーマップを入力するのではなく、℃の配列を0〜35℃で正規化して3チャンネルに複製しRAFTへ渡します。

RealとFakeは同じRAFT重み・反復数・温度範囲・フロー向き・格子を使います。マニフェストに時刻、位置、重みハッシュ、緯度経度配列ハッシュ、入力ハッシュ、処理時間を保存します。学習時には条件の一致と全入力時刻が学習期間内かを検査します。Realは同一位置・日時の教師ではなく、独立したフロー分布の標本です。

| キャッシュ | 内容 | 再作成が必要な変更 |
|---|---|---|
| Real `.npz` | 3×256×256のJCOPEフロー特徴＋メタデータ | RAFT重み・反復数・格子・前処理 |
| Stage1 `.npz` | 復元3枚、2組の特徴6ch、対象観測値・マスク＋メタデータ | 上記に加え第1段階重み・衛星入力 |

保存先のフォルダは専用にし、別形式npzを混在させないでください。既存キャッシュを上書きしません。補正後フローは出力が更新されるため、キャッシュで代用できません。

## サーバーでの実行手順

プロジェクト直下で実行します。`BASE` は実際のフローなし・平均NN方式の学習済みアノマリーチェックポイントに置き換えてください。`ROW`・`COL` は既存の比較対象パッチの位置です。11時刻すべてで陸を含まない場所を指定してください。

```bash
cd /workspace/sst-inpainting-code
BASE=/workspace/sst-inpainting-code/outputs/main_training_baseline_epoch20_001/checkpoints/anomaly/latest.pth
CACHE=/data2/itoh/datas/flow_gan_check_001
ROW=0
COL=0
mkdir -p "$CACHE/input" "$CACHE/stage1" "$CACHE/real"
```

`ROW=0 / COL=0` は指定方法の例であり、海上位置であることを保証しません。既存 `preview_input.json` 等で比較地点の原点を確認して変更してください。

① 既存prepareでひまわり11枚を切り出します。下記日時も対象データのある時刻に変更できます。

```bash
python3 -m src.train.flow_refinement prepare \
  --data-root /data2/itoh/datas/unified_sst \
  --target-time 2025-05-10T00:00:00 --row "$ROW" --col "$COL" \
  --output "$CACHE/input/satellite.npz"
```

② 第1段階とそのフロー特徴を事前計算します。

```bash
python3 -m src.train.train_stage2 stage1 \
  --input "$CACHE/input/satellite.npz" --base-checkpoint "$BASE" \
  --output "$CACHE/stage1/sample001.npz" --device cuda --iterations 4
```

③ ひまわり格子に整列済みのJCOPEからReal特徴を作ります。このコマンドは指定時刻と6時間後の1ペアのみです。位置未指定時は両時刻とも有限な最初の256パッチを選びます。`--row / --col` で位置指定も可能です。

```bash
python3 -m src.train.train_stage2 real \
  --simulation-root /data2/itoh/datas/JCOPE-T_aligned \
  --time 2025-05-10T00:00:00 \
  --output "$CACHE/real/sample001.npz" --device cuda --iterations 4
```

④ 1更新だけのsmokeを実行します。第1段階の再学習は行いません。

```bash
python3 -m src.train.train_stage2 train \
  --stage1-cache "$CACHE/stage1" --real-cache "$CACHE/real" \
  --output outputs/flow_gan_stage2_smoke_001 \
  --start 2025-01-01 --end 2025-12-31 \
  --iterations 4 --device cuda --smoke
```

`--smoke` を外すと `--epochs` と `--steps` に従い学習します。ここでstepsは1エポックあたりの乱数サンプリング更新回数で、データ全件走査ではありません。最小確認が終わるまで1組を反復した結果を精度評価に使わないでください。複数の日時・位置について②③を別名で保存して標本を増やせます。2026年評価用のデータは2025年の学習キャッシュへ混在させません。

## smokeの合格条件・出力

- `flow_only_refiner_grad_norm > 0`：フロー敵対的損失**単独**を逆伝播したRefinerの勾配ノルム。有限でなければ失敗します。
- `refiner_changed: true`：更新前後でRefinerの重みが変わっています。
- `raft_unchanged: true`：RAFTの全パラメータが完全一致し、勾配も未蓄積です。
- 不合格時は例外で停止し、`smoke_passed` を出しません。

`report.json`：合否、事前計算時間、学習各処理時間、CUDA使用時の最大割当メモリ。
`training.jsonl`：各損失、選択ペア、勾配検査、時間。
`epoch_001.png`：第1段階、補正後、補正量、低Realスコアマップ。
`preview.npz`：画像配列と識別スコア。
`latest.pth`：RefinerとFlow識別器の重み。第1段階・RAFTの重みは含みません。
`settings.json`：実行引数。

計測はCUDA同期を挟むため、単なるGPU処理投入時間ではなく処理完了までの時間です。ロード、データ転送、CNN順伝播、補正後RAFT、識別器更新、損失計算、フロー単独勾配検査、生成器逆伝播・更新を分離します。初回のみの勾配検査は追加逆伝播なので、通常更新時間とは分けて判断してください。最初の実行は初期化の影響も受けます。

低Realスコアは物理異常の確定位置・確率ではありません。1更新の識別器では意味のある異常検出を期待しないでください。フロー分布が近づいても、渦の位置や水温が正しいことは別途検証が必要です。

## テスト

```bash
python3 -m pytest -q tests/test_flow_gan_stage2.py
```

公式FlyingChairs重みがある場合、実RAFT・128パッチ・1反復でフロー損失のみの逆伝播と固定重みを検証します。サーバーsmokeの256パッチ・4反復での速度や精度を、このローカル検査結果から推定しないでください。
