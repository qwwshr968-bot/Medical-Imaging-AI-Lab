import streamlit as st


_ROWS = """工作台|Dashboard|ダッシュボード
病例浏览|Case Viewer|症例ビューア
数据准备|Data Preparation|データ準備
训练中心|Training Center|学習センター
模型评价|Model Evaluation|モデル評価
推理|Inference|推論
标注比较|Annotation Comparison|アノテーション比較
实验管理|Experiment Management|実験管理
系统日志|System Logs|システムログ
训练|Training|学習
验证|Validation|検証
挑战推理|Challenge inference|チャレンジ推論
方向体模|Orientation phantom|方向確認ファントム
病例集合|Case cohort|症例セット
病例 · 无公开标签|Case (no public reference)|症例（公開ラベルなし）
病例 · 有参考标签|Case (with reference)|症例（参照ラベルあり）
从本地路径加载兼容的 Checkpoint|Load a compatible local checkpoint|互換性のあるローカルチェックポイントを読み込む
Checkpoint 路径|Checkpoint path|チェックポイントのパス
本地模型权重|Local model weights|ローカルモデルの重み
进程已结束，可从最近完整轮次恢复|Worker exited. Resume from the latest completed epoch.|プロセスが終了しました。最後に完了したエポックから再開できます。
训练 / 验证 / 内部测试|Train / validation / held-out test|学習 / 検証 / 保留テスト
不可用|Unavailable|利用不可
磁盘可用|Disk space available|ディスク空き容量
Phase 0 硬件记录 · Windows 11 · Intel i7-14650HX · 32 GiB RAM|Phase 0 hardware: Windows 11 · Intel i7-14650HX · 32 GiB RAM|フェーズ0の環境：Windows 11 · Intel i7-14650HX · 32 GiB RAM
正式模型|Baseline model|ベースラインモデル
等待正式实验|Baseline not started|ベースライン未開始
最近任务|Recent runs|最近の実験
实验|Run|実験
状态|State|状態
病例数|Cases|症例数
HU 截断|HU clipping range|HUクリッピング範囲
HU 下界须小于上界|The lower HU bound must be below the upper bound.|HUの下限は上限より小さくしてください。
二维输入尺寸|2D input size|2次元入力サイズ
每病例每轮采样切片数|Slices per case per epoch|症例・エポックあたりのスライス数
训练阳性切片比例|Target fraction of positive slices|陽性スライスの目標比率
随机旋转上限（度）|Maximum random rotation (degrees)|ランダム回転の上限（度）
缩放扰动|Scale perturbation|スケール変動
训练噪声标准差|Training noise SD|学習ノイズの標準偏差
强度偏移上限|Maximum intensity shift|強度シフトの上限
预处理修改仅用于本页预览。需要训练采用这些修改时，请在训练中心显式带入。|These preprocessing edits are for preview. Apply them explicitly in the Training Center to use them for training.|前処理の変更はプレビュー用です。学習に使用するには学習センターで明示的に適用してください。
训练病例|Training case|学習症例
轴位层|Axial slice|横断スライス
预处理|Preprocessing|前処理
同步增强|Paired augmentation|画像・ラベルの同時拡張
同一批切片反复拟合 · 关闭增强|Repeated fitting to one batch; augmentation disabled|同一バッチに反復適合（データ拡張なし）
默认配置 · configs/baseline.yaml|Default configuration · configs/baseline.yaml|既定の設定 · configs/baseline.yaml
**本次有效配置 · 实验目录将保存同一份 config.yaml**|**Effective configuration. This exact config.yaml is saved with the run.**|**実効設定。実験ディレクトリに同一の config.yaml を保存します。**
参数|Parameter|パラメータ
方案默认值|Default|既定値
本次有效值|Effective value|実効値
与 Baseline 默认配置一致|Matches Baseline defaults|ベースラインの既定設定と一致
我确认使用上表中的非方案参数|I approve the deviations shown above.|上記の既定設定との差分を承認します。
我已授权按上方配置执行本次正式训练|I authorize formal training with the configuration shown above.|上記の設定で正式な学習を行うことを承認します。
实验类型|Experiment type|実験の種類
带入数据准备页的预处理修改|Apply preprocessing edits from Data Preparation|データ準備ページの前処理変更を適用
学习率|Learning rate|学習率
开始训练|Start training|学習を開始
任务|Run|実験
停止此任务|Stop this run|この実験を停止
恢复任务前核对已保存的配置|Review the saved configuration before resuming|再開前に保存済みの設定を確認
恢复中断的任务|Resume interrupted run|中断した実験を再開
近期轮次实测|Recent epochs|直近の実測エポック
Pilot 外推|Pilot extrapolation|予備実験からの推定
训练 Loss · 分层采样的切片，按实验配置增强|Training loss · stratified slices with configured augmentation|学習損失 · 層化抽出スライス、設定に基づく拡張あり
验证 Loss · 完整体积、无增强，与训练 Loss 的采样分布不同|Validation loss · full volumes without augmentation; different sampling from training|検証損失 · 全ボリューム、拡張なし。学習時とはサンプリングが異なります。
验证 Precision / Recall（病例均值）|Validation precision / recall (mean across cases)|検証の適合率・再現率（症例平均）
下载 Baseline 001 实验报告|Download Baseline 001 report|Baseline 001 レポートをダウンロード
差异分析轴位层|Axial slice for error analysis|誤差解析の横断スライス
绿 TP · 红 FP · 蓝 FN|Green TP · red FP · blue FN|緑 TP · 赤 FP · 青 FN
绿参考边界 · 橙预测边界|Green reference · orange prediction|緑：参照境界 · 橙：予測境界
评价集合|Evaluation cohort|評価セット
验证首例（调试）|First validation case (debug)|検証の先頭症例（デバッグ）
完整验证集|Full validation set|全検証セット
内部测试集|Held-out test set|保留テストセット
最终方案已冻结，确认解锁内部测试集|I confirm that the protocol is frozen and authorize held-out test access.|最終プロトコルを固定し、保留テストの使用を承認します。
执行完整病例评价|Evaluate full cases|症例全体を評価
暂无已保存的病例级评价|No saved case-level evaluation|保存済みの症例別評価はありません
评价记录|Evaluation record|評価記録
查看内部测试结果需要解锁|Held-out test access is required to view these results.|結果の閲覧には保留テストの使用承認が必要です。
Dice 区间|Dice range|Diceの範囲
导出病例 CSV|Export case CSV|症例別CSVを出力
病例分析（低 Dice 优先）|Case analysis (lowest Dice first)|症例解析（Diceの昇順）
解剖区域|Anatomical region|解剖学的領域
错误类型|Error type|誤差の種類
漏分割|Undersegmentation|過小分割
误分割|Oversegmentation|過大分割
肝门区域|Hepatic hilum|肝門部
肝脏边界|Liver boundary|肝境界
邻近组织|Adjacent tissues|隣接組織
其他|Other|その他
人工观察与可能原因|Manual observations and possible causes|目視所見と推定要因
保存分析记录|Save review note|レビュー記録を保存
本地 CT 文件路径（.nii 或 .nii.gz）|Local CT path (.nii or .nii.gz)|ローカルCTのパス（.nii または .nii.gz）
同时导出概率图|Also export probability map|確率マップも出力
另存最大连通域后处理结果|Save largest-component postprocessing separately|最大連結成分の後処理結果を別途保存
运行推理|Run inference|推論を実行
导出目录|Export directory|出力先
参考标签病例|Reference annotation case|参照アノテーションの症例
ITK-SNAP 标注文件路径|ITK-SNAP annotation path|ITK-SNAPアノテーションのパス
显存不足可降低 Batch size。张量应为 N×1×H×W，输出为 N×2×H×W。空间不一致时请复核参考 CT、方向、原点与矩阵。标签值应为 0/1/2。Loss NaN 时核对输入与学习率。权重加载失败时核对模型配置。文件缺失时核对 dataset.json 和本地目录。|Review GPU memory, tensor shapes (N×1×H×W to N×2×H×W), CT geometry, label codes 0/1/2, loss, checkpoint compatibility and the local dataset manifest when diagnosing errors.|障害時はGPUメモリ、テンソル形状（N×1×H×WからN×2×H×W）、CTの空間情報、ラベル値0/1/2、損失、重みの互換性、ローカルデータのマニフェストを確認してください。
操作失败，请核对输入或查看系统日志。|Operation failed. Review the input or system logs. |操作に失敗しました。入力値またはシステムログを確認してください。
切面|Plane|断面
切片|Slice|スライス
CT 窗|CT window|CTウィンドウ
轴位|Axial|横断面
冠状位|Coronal|冠状面
矢状位|Sagittal|矢状面
腹部软组织|Abdominal soft tissue|腹部軟部組織
肝窗|Liver window|肝ウィンドウ
肺窗|Lung window|肺ウィンドウ
骨窗|Bone window|骨ウィンドウ
窗位 HU|Window level (HU)|ウィンドウレベル (HU)
窗宽 HU|Window width (HU)|ウィンドウ幅 (HU)
标签透明度|Mask opacity|マスクの不透明度
仅显示轮廓|Contours only|輪郭のみ
整体肝脏|Whole liver|全肝
肝脏|Liver|肝臓
肿瘤|Tumor|腫瘍
颜色| color|の色
原始尺寸|Native shape|元のサイズ
间距|Voxel spacing|ボクセル間隔
方向|Orientation|方向
原点 RAS|RAS origin|RAS原点
整体肝脏 mL|Whole liver (mL)|全肝 (mL)
肝实质 mL|Parenchyma (mL)|肝実質 (mL)
肿瘤 mL|Tumor (mL)|腫瘍 (mL)"""

_TEXT = {zh: {"English": en, "日本語": ja} for zh, en, ja in
         (line.split("|") for line in _ROWS.splitlines())}


def tr(zh, en=None, ja=None, **values):
    language = st.session_state.get("ui_language", "中文")
    if en is not None:
        template = {"中文": zh, "English": en, "日本語": ja}[language]
    else:
        template = _TEXT.get(zh, {}).get(language, zh)
    return template.format(**values) if values else template
