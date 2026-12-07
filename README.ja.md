# Medical Imaging AI Lab

**2D U-Net による全肝自動セグメンテーション**

[English](README.md) · [简体中文](README.zh-CN.md)

医学画像を学ぶ学部生が研究設計、画像の品質確認、結果の解釈を主導し、AI コーディングエージェントがソフトウェア実装を支援しました。公開データ MSD Task03 Liver を用い、症例単位で学習92例、内部検証19例、保留テスト20例に固定分割しました。内部検証19例の平均 Dice は第10エポックで **0.9082**、第12エポックで最高の **0.9116** を記録しました。保留テストの評価は未実施です。

## 再現手順

1. Windows x64、Python 3.12、対応する NVIDIA GPU を用意し、英語版 README の手順で仮想環境と依存関係をセットアップします。
2. [MSD公式配布元](https://medicaldecathlon.com/dataaws/) から Task03 Liver を取得し、`data/raw/Task03_Liver/` に展開します。
3. `start_app.bat` を実行し、言語メニューで「日本語」を選びます。症例確認、前処理、学習、評価、推論、実験管理の各画面を使用できます。既存ログの記録言語は保持されています。
4. `configs/splits.json` と固定設定を使用してください。正式学習と再開の実行方法は英語版 README に記載しています。

データとCT由来の図は [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) に従います。出典は [Antonelli et al., The Medical Segmentation Decathlon](https://doi.org/10.1038/s41467-022-30695-9) です。

