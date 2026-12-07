# Medical Imaging AI Lab — 中文说明

[English](README.md) · [日本語](README.ja.md)

Baseline 001 在 19 例内部验证病例上的平均 Dice 为第 10 轮 **0.9082**、第 12 轮 **0.9116**（当前最佳）。划分为 92 例训练、19 例内部验证和 20 例封存测试。打开平台后可切换中文、English 或日本語。

## 复现与运行

在 Windows x64、Python 3.12 和 CUDA NVIDIA GPU 上按[英文指南](README.md)建立虚拟环境。从[MSD](https://medicaldecathlon.com/dataaws/)获取 Task03 Liver，验证归档 MD5 后解包到项目数据目录。双击 start_app.bat，选择界面语言。使用冻结的配置与划分复现。

[真实逐轮结果](docs/assets/baseline_epochs.csv) · [英文摘要](docs/assets/Executive_Summary_EN.pdf)
