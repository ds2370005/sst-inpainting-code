# 固定DFCを接続する実装確認学習

## 目的と構成

2025年・2026年の各4～6月を使う10エポックの実装確認実験です。2025年で学習し2026年で評価する本学習とは異なり、この実験の2026年データは未学習評価用には使えません。

1. 9時刻の観測済みSSTを平均し、平均画像に残った欠損を最近傍補間します。
2. 各時刻の偏差と観測マスクを作ります。
3. FlyingChairs学習済みRAFTを固定し、隣接8組の前向き・後ろ向きフローを推定します。
4. 移動元・移動先で観測できないフロー領域を欠損とし、境界を2画素拡張して固定DFCの2段階で補完します。
5. 偏差・観測マスク・補完後の横移動・縦移動・利用可能マスクの5特徴を結合し、1×1×1畳み込みで1特徴にして既存のアノマリー生成器へ渡します。
6. 基準SSTに推定偏差を足したSSTで、既存の再構成損失と大域識別器のAdversarial Lossを計算します。GANだけ学習します。

最後の時刻には次の画像がないためフロー3特徴を0にします。利用可能マスクは補完後フローが有限で移動先が画像範囲内であることだけを表し、精度・観測の有無を保証しません。元の観測マスクは別の入力特徴として保持します。9枚すべてに観測がないサンプルではフロー特徴を0にします。

## 今回含めない処理

DFCの再学習、移動速度上限、往復整合性による信頼度判定、水温の再帰的伝播、復元後の局所補正ネットワークは追加していません。Xuの公式モデル構造・既存重みを使用しますが、FlowNet2をRAFTへ置換し、256パッチ・8組のフローへ接続した比較実験であり、原論文の完全再現ではありません。DFCの11組の時間窓は端で反復します。

## 保存と負荷

RAFT・DFCは勾配を計算せず、正規化統計も固定します。両者の重みも生成器チェックポイントに保存するため、復元時には配布重みを別途読み直しません。従来のRAFTのみのチェックポイントとは設定署名を分け、誤った組合せを拒否します。

DFCは各サンプルの往復フローに対するCPU初期補間とネットワーク推論を追加します。従来の実行時間から10エポックの時間を推測せず、まずsmokeと最初のエポックで確認してください。学習ログのフロー特徴の所要時間にはDFC処理も含まれます。保存するチェックポイント容量も増えます。

## サーバーで実行

リポジトリ直下で実行します。未取得の場合は先に `python3 -m data_tools.download_raft_weights` と `python3 -m data_tools.download_dfc_weights` を実行します。追加依存は `requirements_dfc.txt` を参照してください。

```bash
python3 main.py \
  --config config_temporal_mean_dfc.yaml \
  --data-root /data2/itoh/datas/unified_sst \
  --assimilation-root /data2/itoh/datas/JCOPE-T_physical_pool \
  --run-dir outputs/temporal_mean_dfc_smoke_001 \
  --start-at anomaly --stop-after anomaly --smoke
```

smoke成功後、別の出力先で10エポックを開始します。

```bash
mkdir -p logs
nohup python3 -u main.py \
  --config config_temporal_mean_dfc.yaml \
  --data-root /data2/itoh/datas/unified_sst \
  --assimilation-root /data2/itoh/datas/JCOPE-T_physical_pool \
  --run-dir outputs/training_temporal_mean_dfc_epoch10_001 \
  --start-at anomaly --stop-after anomaly \
  --epochs 10 --batch-size 32 --num-workers 0 \
  > logs/training_temporal_mean_dfc_epoch10_001.log 2>&1 < /dev/null &
echo "学習PID: $!"
```

この変更ではサーバーでの学習は開始していません。既存の学習結果も変更していません。
