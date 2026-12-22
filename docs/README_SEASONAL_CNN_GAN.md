# 年間JCOPEのCNN事前学習と月別フローGAN

プロジェクト直下で実行する。第1段階は前回の固定済み出力（前・対象・後の3枚と2組のフロー）を再利用する。

```bash
python3 -u -m src.train.seasonal_gan --smoke --device cuda --resume
python3 -u -m src.train.seasonal_gan --phase maps --device cuda --resume
python3 -u -m src.train.seasonal_gan --device cuda --resume
```

最初は各月1組、CNN・GANそれぞれ1エポックの動作確認。標準偏差を推定できないため、特徴損失の大小を解釈しない。2行目を省略して3行目だけでも年間処理からGANまで実行できる。再開は同じ引数で行う。フローはファイル単位、学習は完了エポック単位、統計は月単位。出力条件を変更する場合は --output を分ける。

- --input /data2/itoh/datas/JCOPE-T_aligned の格子と補間済みデータを使用。不足時は --raw /data2/itoh/JCOPE-T の0m原本から補間。
- --cache /data2/itoh/datas/jcope_flow_2025 に画像座標のdx、dyを保存。1650角・全1459組で約31.8 GB。書き込み前にマウントを確認する。旧季節統計だけから各時刻の特徴は復元できない。
- --stage1 /data2/itoh/datas/flow_gan_check_epoch10_001 は既存のmanifest.jsonとstage1キャッシュ。実装確認用6か月の全登録サンプルを学習する。2026年を含むので独立評価用の重みには使用しない。
- --output outputs/monthly_gan_2025 に結果を保存。smokeでは既定のcacheに _monthly_smoke、outputに _smoke が付く。

## CNN

2025年のUTC 00・06・12・18時から6時間後までの年内ペアを開始月で分類。固定RAFTの4反復で全域推定する。海陸と境界処理は README_SEASONAL_FLOW.md を参照。共通の畳み込みオートエンコーダを既定10エポック（--ae-epochs）学習する。毎回全時刻をシャッフルし、1ペアにつき有効率70%以上の256角を1枚ランダム抽出。入力は右・下を正とする画素変位と大きさ。3→16→8チャネル、空間を1/4に圧縮、復号した3成分を有効画素L1で学習する。

学習後の同一Encoderで全ペアの全域を再計算する。受容野に欠測があるセルを除き、各月の座標・チャネル別の平均、母標準偏差、有効数を202501.npz〜202512.npzに保存する。features_mean_ch1.png〜ch8、features_std_ch1.png〜ch8は各チャネルの12か月を同じ色範囲で比較する。features_count.pngは有効件数。特徴は学習された応答であり、渦度そのものではない。

## 第2段階（B案）

Refinerは前・対象・後のSSTと2組のフローの計9チャネルから中央画像の補正量を出す。異常度マップや補正ゲートは使用しない。反射パディング、9角の局所平均差、最大±2℃の制限は維持する。推論時は第1段階の3枚とフローがあれば月別統計は不要。

学習では中央時刻のUTC月を選ぶ。2026年4月1日00時なら、前の画像が3月でも両ペアに202504.npzを使う。対象座標で参照平均と標準偏差を補間し、有効件数8件未満の格子を除外する（smokeは1件）。補正後の2組を固定RAFTと固定Encoderで再計算し、各チャネルの差を標準偏差（最小0.001）で割り、ゼロに対するSmooth L1を有効格子・チャネル・2組で平均する。閾値は設けていない。PatchGANのRealは同じ月のJCOPE海上パッチからランダムに選ぶ。

生成器損失は観測L1 + 0.1×敵対的損失 + 0.1×識別器特徴マッチング + 0.01×補正二乗平均 + --strength（既定0.1）×月別特徴損失。既定10エポック。初回の勾配はmonth_gradient.json、各エポックはgan_loss.json、重みはgan.pthに保存する。固定プレビューのPNGとNPZに補正前後のSST、補正量、参照年月と補正前後の特徴損失を記録する。損失低下だけで渦の復元は判断できない。
