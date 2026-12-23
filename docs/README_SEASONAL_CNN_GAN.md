# 年間JCOPEのCNN事前学習と月別フローGAN

プロジェクト直下で実行する。第1段階は前回の固定済み出力（前・対象・後の3枚と2組のフロー）を再利用する。

```bash
python3 -u -m src.train.seasonal_gan --smoke --device cuda --resume
python3 -u -m src.train.seasonal_gan --phase maps --device cuda --resume
python3 -u -m src.train.seasonal_gan --device cuda --resume
```

最初は各月1組、CNN・GANそれぞれ1エポックの動作確認。標準偏差を推定できないため、特徴損失の大小を解釈しない。2行目を省略して3行目だけでも年間処理からGANまで実行できる。再開は同じ引数で行う。フローはファイル単位、学習は完了エポック単位、統計は月単位。出力条件を変更する場合は --output を分ける。

- --input /data2/itoh/datas/JCOPE-T_aligned の格子と補間済みデータを使用。不足時は --raw /data2/itoh/JCOPE-T の0m原本から補間。
- --cache /data2/itoh/datas/jcope_flow_2025_valid に画像座標のdx、dyを保存。1650角・全1459組で約31.8 GB。書き込み前にマウントを確認する。旧季節統計だけから各時刻の特徴は復元できない。
- --stage1 /data2/itoh/datas/flow_gan_check_epoch10_001 は既存のmanifest.jsonとstage1キャッシュ。実装確認用6か月の全登録サンプルを学習する。2026年を含むので独立評価用の重みには使用しない。
- --output outputs/monthly_gan_2025_valid に結果を保存。smokeでは既定のcacheに _monthly_smoke、outputに _smoke が付く。

## CNN

2025年のUTC 00・06・12・18時から6時間後までの年内ペアを開始月で分類。固定RAFTの4反復で全域推定する。海陸と境界処理は README_SEASONAL_FLOW.md を参照。共通の畳み込みオートエンコーダを既定10エポック（--ae-epochs）学習する。毎回全時刻をシャッフルし、1ペアにつき有効率70%以上の256角を1枚ランダム抽出。入力は右・下を正とする画素変位と大きさ。3→16→8チャネル、パディングなしで256角から62角に圧縮し、復号した3成分を有効画素L1で学習する。

学習後の同一Encoderで全ペアの全域を再計算する。受容野に欠測があるセルを除き、各月の座標・チャネル別の平均、母標準偏差、有効数を202501.npz〜202512.npzに保存する。features_mean_ch1.png〜ch8、features_std_ch1.png〜ch8は各チャネルの12か月を同じ色範囲で比較する。features_count.pngは有効件数。特徴は学習された応答であり、渦度そのものではない。

## 第2段階（B案）

Refinerは前・対象・後のSSTと2組のフローの計9チャネルから中央画像の補正量を出す。異常度マップや補正ゲートは使用しない。3層の畳み込みと9角の局所平均はパディングなしで計算し、中央242角に最大±2℃の補正を加える。外周7画素は第1段階の値を維持する。推論でも FlowGANRefiner(valid_only=True) を使用する。推論時は第1段階の3枚とフローがあれば月別統計は不要。

学習では中央時刻のUTC月を選ぶ。2026年4月1日00時なら、前の画像が3月でも両ペアに202504.npzを使う。対象座標で参照平均と標準偏差を補間し、有効件数8件未満の格子を除外する（smokeは1件）。補正後の2組を固定RAFTと固定Encoderで再計算し、各チャネルの差を標準偏差（最小0.001）で割り、ゼロに対するSmooth L1を有効格子・チャネル・2組で平均する。閾値は設けていない。PatchGANのRealは同じ月のJCOPE海上パッチからランダムに選ぶ。

生成器損失は観測L1 + 0.1×敵対的損失 + 0.1×識別器特徴マッチング + 0.01×補正二乗平均 + --strength（既定0.1）×月別特徴損失。既定10エポック。初回の勾配はmonth_gradient.json、各エポックはgan_loss.json、重みはgan.pthに保存する。固定プレビューのPNGとNPZに補正前後のSST、補正量、参照年月と補正前後の特徴損失を記録する。損失低下だけで渦の復元は判断できない。

## 反射パディング廃止後の再計算

旧版の年間フロー、重み、月別統計は保存しておく。新しい既定の保存先で、RAFTから再実行する。第1段階のキャッシュは共通。Encoderの受容野は10画素、中心は4.5+4kで、1650角は411角になる。復号時は入力の行・列ともに添字6〜247と比較する。PatchGAN内部のゼロパディングと既存のRAFT本体は変更していない。新旧で格子中心が異なるため、比較には緯度と経度を使用する。

## 本学習（2025年の全候補、20エポック）

プロジェクト直下で次を実行する。

```bash
python3 -u -m src.train.main_monthly_gan --device cuda --resume
```

- 第1段階は outputs/main_training_baseline_epoch20_001/checkpoints/anomaly/latest.pth を固定。指定期間とエポックを照合する。
- outputs/monthly_gan_2025_valid の学習済みEncoder、12か月の統計と年間JCOPEフローを再利用する。実装確認用のGANと衛星キャッシュは引き継がない。
- 月128件の上限を外し、対象の54時間前から6時間後までの11時刻がすべて2025年内の候補を使用する。陸を含むパッチ、履歴不足、対象画像の観測率が0%または100%の場合などは除く。0件の月も monthly_samples.json に残す。2026年1〜9月は評価用に保留する。
- /data2/itoh/datas/main_stage1_2025_valid に3枚の復元画像とフローなどを保存する。約5万件の場合、配列の圧縮前で約134 GiB。保存先のマウントと空き容量を確認する。
- outputs/main_monthly_gan_epoch20_001 に本学習結果を保存する。同じコマンドで再開すると事前計算済みのファイルを検査し、GANは最後に完了したエポックから続行する。
