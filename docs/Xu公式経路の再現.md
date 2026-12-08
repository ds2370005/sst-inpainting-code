# Xu公式経路の再現状況

## 2026年12月4日の確認結果

**完全再現は未実行です。** `visualize/run_xu_official.py` の事前確認をローカルで実行しましたが、Apple SiliconのmacOSではCUDAが利用できず、公式FlowNet2の3種類のCUDA拡張も読み込めませんでした。事前確認の記録は `outputs/flamingo_xu_official_001/preflight.json` です。復元結果は生成していません。

## 呼び出す構成

公式READMEの物体除去デモに合わせ、公式 `tools/video_inpaint.py` を次の構成で呼び出します。

- FlowNet2: `FlowNet2_checkpoint.pth.tar`
- ResNet101のDFC: `resnet101_movie.pth`
- 公式のフロー誘導伝播とDeepFill: `imagenet_deepfill.pth`
- デモ記載の入力解像度: 512×832

前回のRAFT、ResNet50の2段階構成、独自の背景輸送は使いません。公式の物体除去デモはResNet101構成です。「完全再現には必ず3段階が必要」という意味ではありません。3段階のResNet50構成は別の固定領域デモです。

## 未解決の条件

1. CUDA対応Linux環境が必要です。公式コードはPython 3.6/PyTorch 0.4.0でテストされています。現在の学習環境へ古い依存関係を上書きしないでください。
2. `correlation_cuda`、`resample2d_cuda`、`channelnorm_cuda` のビルドが必要です。RTX A6000などの新しいGPUで当時の環境がそのまま動くかは未検証です。
3. 公式配布フォルダを確認しましたが、`resnet101_movie.pth` のダウンロード先を確認できていません。無作為な重みやResNet50で代用しません。
4. DAVISフラミンゴ80枚とマスクは取得済みですが、作者の公開GIFに使われたマスクと完全に同じかは未確認です。

公式配布フォルダ: https://drive.google.com/drive/folders/1Nh6eJsue2IkP_bsN02SRPvWzkIi6cNbE

公式リポジトリ: https://github.com/nbei/Deep-Flow-Guided-Video-Inpainting

FlowNet2提供元: https://github.com/NVIDIA/flownet2-pytorch

## 準備後の呼び出し

3つの重みを `weights/xu_official/` に配置し、専用の実行環境から実行します。以下は環境・重みの準備後のコマンドであり、現在のサーバーで動作確認済みではありません。

```bash
python3 -m visualize.run_xu_official \
  --input data/flamingo_source/DAVIS \
  --weights weights/xu_official \
  --output outputs/flamingo_xu_official_002 \
  --execute
```

`--execute` を省くと事前確認だけです。出力先は空の場所を指定します。事前確認を通っても、CUDA演算の互換性や重みの形状が適合することまでは保証しません。

入力を専用出力フォルダへコピーし、マスクはDAVISの前景ラベルを0/255へ変換します。公式コードが入力の親に書く中間生成物もこの出力内に収まります。公式プログラムのログは `official.log` に保存されます。
