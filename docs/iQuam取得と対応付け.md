# iQuam取得とひまわりへの対応付け

保存先は `/data2/itoh/datas/iquam/` です。サーバー側の実データの取得・処理は、このPCでは実行していません。

## 残りの取得

プロジェクトのルートで実行します。事前に `df -h /data2/itoh/datas/iquam/raw` で目的のディスクを確認してください。

```bash
mkdir -p logs
nohup python3 -u -m data_tools.download_iquam \
  --output /data2/itoh/datas/iquam/raw \
  --months 202602 202603 202604 202605 202606 202607 202608 202609 \
  --limit-rate 5M \
  > logs/download_iquam_2026.log 2>&1 < /dev/null &
```

公式一覧から年月ごとの最新版を選択します。curlの外側で最大10回再試行し、途中ファイルを保持して再開します。全変数を分割読み出しできた後に正式名へ変更し、URL・サイズ・SHA256を `download_manifest.json` に記録します。検査時はディスク読み出しが発生します。既存の正式ファイルも検査して再利用し、破損は自動で削除しません。

`--list-only` でダウンロードせず選択結果を確認できます。取得時期により最新版は変わるため、比較実験では保存した版を固定してください。

## 対応付け

まず取得済みの1月だけで確認できます。

```bash
python3 -m data_tools.match_iquam \
  --input /data2/itoh/datas/iquam/raw \
  --satellite-root /data2/itoh/datas/unified_sst \
  --output /data2/itoh/datas/iquam/matchups_202601_001 \
  --start 20260101 --end 20260131
```

9か月分の取得後は次のように実行します。

```bash
python3 -m data_tools.match_iquam \
  --input /data2/itoh/datas/iquam/raw \
  --satellite-root /data2/itoh/datas/unified_sst \
  --output /data2/itoh/datas/iquam/matchups_202601_202609_001 \
  --start 20260101 --end 20260930 \
  --max-minutes 30 --max-km 3
```

## 条件と出力

- 種類2（漂流ブイ）・4（沿岸係留ブイ）、品質5、水温有効、ひまわりの格子範囲内を対象にします。種類は `--platform-types` で変更可能です。
- 既存の短い名前 `202601_iquam_fv02.0.nc` と公式名の両方を認識します。同じ月の複数版は最も新しい版だけを使います。
- 年月日時分秒をUTCとして解釈し、実在する衛星フレームから最も近い時刻を選びます。等距離なら過去側を選びます。時間差は衛星時刻−ブイ時刻です。
- 緯度経度の最近傍格子を選び、球面距離を計算します。暫定条件は時間差30分以内・距離3km以内です。これは平原論文から転記した閾値ではありません。
- マスクから、雲による欠損と観測済みを区別します。陸地・不明画素は除外します。
- 完全一致する種類・ID・日時・位置・水温の重複を除きます。1衛星画素へ複数ブイ観測が対応する場合は保持します。最終評価では集約方法を別途決めます。
- `matches.csv` にブイ水温（℃）、深度、時刻、位置、対応画素、元衛星水温、時間差・距離、256パッチの候補原点などを保存します。深度不明は空欄で、0mとは扱いません。
- 9時刻の存在、30日履歴の存在、全履歴が指定評価期間内かも保存します。これらは時刻の存在条件であり、パッチ全体が海か、基準SSTを復元可能かまでは保証しません。
- `summary.json` に件数、除外理由、月別件数、ブイ数、使用条件を保存します。失敗時はstatusがcompleteになりません。

これは対応位置・観測を取り出す処理です。新しいブイ位置の推論パッチ作成、チェックポイントによる復元、復元値との誤差計算はまだ行いません。`satellite_sst_celsius` は元の衛星観測であり、復元値ではありません。雲下では空欄です。

1月1〜29日の対応行も保存しますが、現在の厳密な年別評価では過去30日の履歴が年境界を跨ぐため `same_evaluation_period=0` になります。履歴不足の行も勝手に捨てず、後段で評価可能な件数を確認できます。

## 学習済みモデルとブイの精度評価

`visualize/evaluate_iquam.py` は本学習の最終エポックを読み、ブイ位置を中心に256×256のパッチを作って推論します。学習は行いません。基準SSTと復元SSTを同じブイ観測で比較し、自然雲の位置・観測済み位置・両者全体を別集計します。ブイ水温はモデルへの入力に使用しません。

```bash
python3 -u -m visualize.evaluate_iquam \
  --run-dir /workspace/sst-inpainting-code/outputs/main_training_baseline_epoch20_001 \
  --data-root /data2/itoh/datas/unified_sst \
  --matchups /data2/itoh/datas/iquam/matchups_202601_202609_001 \
  --output /workspace/sst-inpainting-code/outputs/buoy_evaluation_epoch20_001 \
  --device cuda --batch-size 8 --preview-count 12 --seed 2026
```

- `metrics.csv`：月別、9か月全観測、月等重み平均のMSE〔℃²〕・RMSE〔℃〕・Bias〔℃〕と件数。
- `overall`：全観測の二乗誤差を平均したMSE、その平方根のRMSE。各月の観測数に応じた重みになります。
- `equal_month_mean`：データがある各月の指標を等重みで平均。月別RMSEの平均は全体RMSEとは異なります。空の月はゼロ扱いせず、利用月数を記録します。
- `predictions.csv`：個々のブイ・時刻・座標・基準水温・復元水温・誤差。
- `monthly_metrics.png`：月別MSE・RMSEの比較図。
- `preview_*.png`：対象観測、補間前9時刻平均、補間後基準SST、推定偏差、復元SST。十字がブイ対応格子です。画像全体の真値はありません。
- `input_*.png`：9時刻の観測入力。
- `preview_*.npz/json`：可視化配列〔℃〕と対応観測情報。評価できたパッチから固定乱数で最大12例を一様抽出します。
- `summary.json`：設定・除外件数・集計値・実行時間。

従来の期間分離を維持するため、30日履歴が評価期間内に存在することを要求します（1月1〜29日は対象外）。現在の9時刻平均モデルは30日履歴自体を入力しませんが、比較条件を固定するためにこの条件を維持しています。学習時と同様、陸・状態不明を含むパッチは除外します。このため沿岸ブイなどに選択偏りがあり、全ブイに対する性能ではありません。雲の多さで評価パッチを除外する処理は追加していません。

ブイの各観測を等重みで数えるため、同じブイ・衛星画素の複数時刻観測も個別に数えます。深度不明、衛星とブイの温度定義の違い、位置・時刻差は残ります。対応表の時刻をUTCとする解釈は、最終的な研究報告前に配布仕様と照合してください。

短い動作確認には別の空の出力先と `--max-patches 10` を指定できます。この場合は先頭10パッチだけの部分評価であり、9か月全体の結果として使用できません。途中停止後の自動再開には対応していません。
