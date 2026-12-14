# 既存復元ネットワークの後段に接続する局所フロー補正

## 今回の実装

第1段階は「9時刻平均＋最近傍補間を基準とするアノマリーGAN」の学習済み重みを固定します。以前のDFC特徴結合実験とは別経路で、DFCや新しい識別器は使用しません。既存のmain.pyの学習処理は変更していません。

対象時刻tに対してt−6h、t、t＋6hを、それぞれ末尾に持つ9時刻窓で第1段階を3回実行します。このため、必要な元入力はt−54h～t＋6hの11枚です。未来1時刻を使用するオフライン復元であり、リアルタイム予測ではありません。範囲端で必要な履歴がない入力は拒否します。

1. 復元した前・対象・後の画像から、対象→前、前→対象、対象→後、後→対象の4方向のRAFTフローを計算します。
2. 対象→参照フローで前後の**実観測SST**を逆ワープします。補間に必要な参照元すべてで観測がある場所に限定します。
3. 往復フローの誤差が1画素以下、復元画像どうしの移送後の温度差が2℃以下の候補を採用し、前後の候補を平均します。
4. 元の対象時刻が欠損していて、候補と第1段階の差が0.25℃以上ある海上画素を補正対象にします。
5. 局所CNNが最大±2℃の残差を推定し、補正対象だけに加えます。元の観測画素は観測値を保持し、候補のない欠損は第1段階のままです。

**1画素・2℃・0.25℃・補正幅±2℃は、初期比較のための仮設定です。論文の推奨値でも、物理的な海流上限でもありません。** config_flow_refinement.yamlで変更できます。往復整合性は正解フローの保証ではありません。雲領域内で両方向とも同じように間違える可能性があります。高いフロー誤差がある位置へ無理に補正せず、信用できる移送情報が得られた位置だけを使う保守的な設計です。

## 後段CNN

入力は基礎復元SST、移送候補、両者の差、観測による支持率、往復誤差、観測マスク、海域マスクの7チャネルです。3×3畳み込みを3層（7→32→32→1）、途中はReLU、末尾はtanhで補正幅を制限します。最後の畳み込みを0で初期化するので、学習前は欠損内の第1段階を変更しません。新しい構造は設計案であり平原・Xuの原論文の構造そのものではありません。

教師のある補正対象でMSE＋0.1×隣接画素の勾配差を最小化します。後段にGAN損失は追加していません。勾配差の係数も仮設定です。評価は補正対象だけでなく、元の欠損海域全体で行います。

## 重みとキャッシュ

第1段階とRAFTは評価モード・勾配なしで実行します。固定特徴をNPZに保存し、後段の各エポックで再計算しません。キャッシュには第1段階とRAFTのSHA256、フロー設定、元入力のSHA256、日時・位置を記録します。異なる構成のキャッシュの混在・学習時と異なる条件での推論を拒否します。第1段階やRAFTを変更したら再キャッシュしてください。

現設定はFlyingChairs学習済みRAFTです。**海面水温向けのRAFT事前学習はまだ実施していません。** 将来の重みはraft_weights_kind: sstとし、チェックポイントにraft_state_dictと、input_spec={representation: sst_celsius_rgb, min_temp: 0.0, max_temp: 35.0}を保存した通常版RAFTを指定できます。この入口だけではSSTへの適応を保証しません。

## サーバーでの手順

以下はリポジトリ直下で実行します。学習済み第1段階、日時、切り出し位置を指定してください。前回と同じ場所ならpreview_input.jsonに記録された位置を使用します。既存ファイルへの上書きは拒否します。

### 1. ひまわりの11時刻を取り出す

```bash
python3 -m src.train.flow_refinement prepare \
  --data-root /data2/itoh/datas/unified_sst \
  --target-time 2025-05-10T00:00:00 \
  --row "$ROW" --col "$COL" \
  --output /data2/itoh/datas/flow_refinement/satellite_001.npz
```

ROWとCOLには非負の切り出し開始位置を設定します。この入力は実データ推論用で、雲の下の正解は含みません。元マスクは各時刻で保持します。海陸マスクは11時刻の陸域の和集合です。

### 2. JCOPEで教師付きの補正実験データを作る

```bash
python3 -m src.train.flow_refinement simulate \
  --simulation-root /data2/itoh/datas/JCOPE-T_aligned \
  --masks /data2/itoh/datas/flow_refinement/satellite_001.npz \
  --target-time 2025-05-10T00:00:00 \
  --row "$JCOPE_ROW" --col "$JCOPE_COL" \
  --output /data2/itoh/datas/flow_refinement/simulation_001.npz
```

初期比較では全11時刻が有限値の海上256×256領域を選びます。JCOPE_ROW/COLはその領域の開始位置です。ひまわりの11枚それぞれのマスクをJCOPEへ適用します。全時刻が同じマスクの入力は拒否します。これはシミュレーションを隠す検証用処理で、ひまわりの自然欠損へ正解を仮定する処理ではありません。truth_cは対象時刻の正解水温で、特徴作成・フロー・第1段階には渡しません。

### 3. 第1段階とフローを計算して保存

```bash
python3 -m src.train.flow_refinement cache \
  --config config_flow_refinement.yaml \
  --base-checkpoint "$BASE_CHECKPOINT" \
  --input /data2/itoh/datas/flow_refinement/simulation_001.npz \
  --output /data2/itoh/datas/flow_refinement/cache_001.npz \
  --device cuda
```

BASE_CHECKPOINTはフロー追加なしの9時刻平均＋NN補間GANの学習済みanomaly/latest.pthです。DFC/RAFT入力型の第1段階は拒否します。キャッシュ作成は各対象・位置で一度行います。実際の学習には複数の日時・位置・雲条件を用意してください。1サンプルだけでは動作確認にしかなりません。

### 4. 後段だけ学習

学習期間とキャッシュ一覧をJSONに記します。パスはJSON所在地からの相対パス、または絶対パスです。

```json
{
  "split": "train",
  "start": "2025-01-01",
  "end": "2025-12-31",
  "files": ["cache_001.npz", "cache_002.npz"]
}
```

```bash
python3 -m src.train.flow_refinement train \
  --config config_flow_refinement.yaml \
  --manifest /data2/itoh/datas/flow_refinement/train.json \
  --output outputs/flow_refinement_train_001 --device cuda
```

教師配列がない自然雲データや、補正対象内に教師がない入力は拒否します。期間境界を越える前後履歴も拒否します。ただし同一サンプルの重複や第1段階・RAFTの学習データとの重複を自動で検出する機能はありません。学習・評価の分離は各段階で確認してください。今あるJCOPEで対応していない期間の教師を作ることはできません。2026年ブイ評価は別の実観測評価として保持してください。

### 5. 学習済み後段で推論・可視化

実観測入力のsatellite_001.npzについても手順3で同じ設定・第1段階を使ってキャッシュを作成します。

```bash
python3 -m src.train.flow_refinement infer \
  --input /data2/itoh/datas/flow_refinement/satellite_cache_001.npz \
  --checkpoint outputs/flow_refinement_train_001/latest.pth \
  --output outputs/flow_refinement_preview_001.npz --device cuda

python3 -m visualize.visualize_flow_refinement \
  --input outputs/flow_refinement_preview_001.npz \
  --output outputs/flow_refinement_figures_001
```

第1段階、移送候補、後段出力、補正量、適用マスク、観測支持率を表示します。JCOPEの教師を含む入力では元の欠損海域全体のMSE・RMSEも保存します。実データの雲下精度はこの画像だけでは判断しません。

## 実装ファイル

- src/models/flow_refinement.py：既存GAN接続、往復整合性、観測移送、局所補正CNN、損失。
- src/train/flow_refinement.py：prepare / simulate / cache / train / inferの実行入口。
- config_flow_refinement.yaml：独立した後段設定。
- visualize/visualize_flow_refinement.py：比較画像と教師がある場合の指標。
- tests/test_flow_refinement.py：方向・固定・観測保持・教師の必要性・学習保存復元のテスト。

コードを作成した段階であり、実データによる後段の学習や精度向上の確認は未実施です。

## 1サンプルのsmoke

`python3 -m src.train.smoke_flow_refinement`を追加しました。`--data-root`、`--simulation-root`、`--base-checkpoint`、`--run-dir`を指定します。日時は`--target-time`で指定でき、既定は2025-05-10T00:00:00です。位置は既存衛星サンプルと11時刻で有限値のJCOPE海上領域から選びます。1サンプル・1エポック・1更新の後、同じ入力を可視化します。この指標は精度評価には使えません。補正対象がない場合は無補正の診断画像を保存し、学習せず非ゼロ終了します。実データの元ファイルは変更しません。
