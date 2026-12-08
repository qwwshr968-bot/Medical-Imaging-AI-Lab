# Medical Imaging AI Lab — 中文说明

[English](README.md) · [日本語](README.ja.md)

本研究对固定留出的全部 20 例 MSD Task03 Liver CT 完成锁模评价。平均测试 Dice 为 **0.9188**（病例级 bootstrap 95% CI 0.8631–0.9502）。第 40 轮在 19 例验证集上取得最高平均 Dice **0.9335**。固定划分为 92/19/20。本次测试属于同一数据源内部留出，外部多中心泛化仍待验证。

## 最终留出测试结果

[Test protocol](docs/assets/final/TEST_PROTOCOL.md) · [Executive summary](docs/assets/final/Executive_Summary_EN.pdf) · [Portfolio](docs/assets/final/Research_Project_Portfolio_EN.pdf) · [Metrics](docs/assets/final/test_summary.csv)

## 复现与运行

在 Windows x64、Python 3.12 和 CUDA NVIDIA GPU 上按[英文指南](README.md)建立虚拟环境。从[MSD](https://medicaldecathlon.com/dataaws/)获取 Task03 Liver，验证归档 MD5 后解包到项目数据目录。双击 start_app.bat，选择界面语言。使用冻结的配置与划分复现。

[真实逐轮结果](docs/assets/final/training_history.csv) · [英文摘要](docs/assets/final/Executive_Summary_EN.pdf)
