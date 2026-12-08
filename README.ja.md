# Medical Imaging AI Lab

**2D U-Net による全肝自動セグメンテーション**

[English](README.md) · [简体中文](README.zh-CN.md)

MSD Task03 Liver の固定保留テスト全20例で、事前に固定した2D U-Netを評価しました。テスト平均 Dice は **0.9188**（症例単位のブートストラップ95% CI 0.8631–0.9502）でした。検証19例の平均 Dice が最高（**0.9335**）となった第40エポックを採用しました。分割は学習92例・検証19例・テスト20例です。同一データセット内の保留評価であり、外部多施設での検証は今後の課題です。

## 保留テストの最終結果

[Test protocol](docs/assets/final/TEST_PROTOCOL.md) · [Executive summary](docs/assets/final/Executive_Summary_EN.pdf) · [Portfolio](docs/assets/final/Research_Project_Portfolio_EN.pdf) · [Metrics](docs/assets/final/test_summary.csv)

## 再現手順

1. Windows x64、Python 3.12、対応する NVIDIA GPU を用意し、英語版 README の手順で仮想環境と依存関係をセットアップします。
2. [MSD公式配布元](https://medicaldecathlon.com/dataaws/) から Task03 Liver を取得し、`data/raw/Task03_Liver/` に展開します。
3. `start_app.bat` を実行し、言語メニューで「日本語」を選びます。症例確認、前処理、学習、評価、推論、実験管理の各画面を使用できます。既存ログの記録言語は保持されています。
4. `configs/splits.json` と固定設定を使用してください。正式学習と再開の実行方法は英語版 README に記載しています。

データとCT由来の図は [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) に従います。出典は [Antonelli et al., The Medical Segmentation Decathlon](https://doi.org/10.1038/s41467-022-30695-9) です。

