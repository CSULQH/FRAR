1. FRAR
FRAR: An Interpretable Landslide Susceptibility Assessment Model Integrating Frequency Ratios and Association Rules
VIF.py is used for factor screening, FR.py calculates the spatial distribution of frequency ratios for each factor, sample_pre.py generates susceptibility sample sets based on frequency ratios, FPgrowth.py computes association rules and obtains susceptibility similarity results, LS_prediction.py spatializes the similarity results, while other Python files represent six comparative machine learning or deep learning methods. 

本仓库实现基于频率比（FR）、样本生成、VIF 共线性分析、传统机器学习与 FP-growth 关联规则的滑坡易发性评价流程。本文档说明软件依赖、数据准备、模型参数、推荐执行顺序、输入输出和常见问题，便于审阅者复现实验结果。

2. 方法流程
```text
静态因子 TIF
   │
   ├─ FR.py ──> 单因子频率比栅格/CSV/图
   │
   ├─ FR_plot.py ──> FR_all_sum.tif + 分布图/累计曲线/阈值分析
   │
   ├─ Susceptibility_sample_gen.py ──> 易发性样本集R1.csv
   │        └─ 拆分为 易发性样本集正.csv / 易发性样本集负1.csv
   │
   ├─ sample_pre.py ──> prediction_samples.csv
   │
   ├─ VIF.py ──> 相关系数矩阵/VIF 结果
   │
   ├─ SVM.py / LR.py / RF.py / CNN.py ──> 机器学习预测与指标
   │
   ├─ FPgrowth.py ──> rule_T.csv / rule_F.csv / similarities_end.csv
   │
   └─ LS_prediction.py ──> similarities-RU.tif

3. 软件依赖
conda create -n frar python=3.9
conda activate frar
conda install -c conda-forge gdal rasterio pyproj
pip install numpy pandas scikit-learn matplotlib seaborn statsmodels mlxtend networkx xlrd openpyxl
# 如需运行 CNN.py
pip install torch torchvision

4. 数据准备
4.1 静态因子 TIF
所有因子 TIF 放入 静态因子/。

要求同一投影、同一分辨率、同一范围、同一 NoData 约定。

文件命名建议为 <因子名>.tif 或 <因子名>_<说明>.tif。因为 sample_pre.py 和 Susceptibility_sample_gen.py 使用 os.path.splitext(filename)[0].split('_')[0] 作为因子列名，下划线前应是最终列名。

若列名为中文，需与 FPgrowth.py 中的 feature_labels_prefix 映射一致；若列名为英文，请同步修改该映射。

当前流程默认约 15 个因子；CNN.py 中硬编码特征数为 15，若因子数不同需修改模型输入维度。

4.2 灾害点 Excel
默认文件名：2009-2025滑坡灾情点-1397.xls。

需包含列：LONGITUDE、LATITUDE，坐标系为 WGS84。

读取 .xls 需要 xlrd；若改用 .xlsx 需要 openpyxl。

4.3 参考栅格与边界
易发性.tif：用于提供空间范围、投影、仿射变换和有效区掩膜。样本生成时要求该栅格有效值 >=0。

行政边界/云南省.shp：用于最终栅格裁剪。若研究区不同，请替换并修改 LS_prediction.py。

4.4 样本 CSV 格式
模型和 FP-growth 读取的正负样本 CSV 编码为 gbk，列结构为：

text
灾害（隐患点）, 经度, 纬度, 因子1, 因子2, ..., 因子N
正样本标签为 1，负样本标签为 0。

易发性样本集正.csv 与 易发性样本集负1.csv 需由 Susceptibility_sample_gen.py 生成的 易发性样本集R1.csv 拆分得到。

prediction_samples.csv 由 sample_pre.py 生成，编码为 gbk，前三列为标签/经度/纬度，后续为因子值。

data_pre_new_process.csv 为 FP-growth 的一热编码输入，编码为 utf_8_sig。

5. 关键参数说明
5.1 FR.py
参数	默认值/说明
raster_folder	静态因子 TIF 目录
landslide_csv	灾害点 Excel
precision	1，仅用于小数格式化
n_bins	10，归一化后严格 10 等分
out_csv	FR_10strict_bins.csv
out_plot	FR_10strict_plots
out_raster	默认 FR_10strict_rasters；建议改为 frequency_ratio_rasters 以匹配后续脚本
5.2 FR_plot.py
参数	默认值/说明
raster_folder	frequency_ratio_rasters
landslide_csv	易发性样本集.csv，需含 经度、纬度、灾害（隐患点）
output_file	FR_all_sum.tif
精度评估阈值	0.6
分布图区间	0.25–0.80，步长 0.05
累计曲线步长	0.01，寻找全域与滑坡样本累计曲线差值最大点
注意：若尚无样本集，可先注释 evaluate_accuracy 及依赖它的绘图/阈值分析，仅生成 FR_all_sum.tif；或使用已有 易发性样本集.csv。

5.3 Susceptibility_sample_gen.py
参数	默认值/说明
ZHD_path	2009-2025滑坡灾情点-1397.xls
feature_path	frequency_ratio_rasters/
reference_tif	易发性.tif
fr_sum_path	FR_all_sum.tif
threshold	1，用于 classify_fr_tifs 二分类
负样本 FR 阈值	0.55，用于统计高/低 FR 区域比例
负样本数量	n_neg = max(1, int(n_pos / ratio))，ratio = high_count / low_count
输出	易发性样本集R1.csv
当前默认 read_from_tif 仅用 FR 比例确定负样本数量，负样本空间位置在参考栅格有效区随机生成；若要严格限制负样本在 FR<0.55 区域，可改用注释中的 read_from_tif_fr_optimized。

5.4 sample_pre.py
参数	默认值/说明
factors_path	frequency_ratio_rasters
输出	prediction_samples.csv，编码 gbk
5.5 VIF.py
参数	默认值/说明
path	静态因子目录，需改为本机路径
输出	VIF分析结果/空间对齐热力图.png、相关系数矩阵.csv、VIF值.csv
5.6 机器学习模型参数
脚本	模型/参数	输出
SVM.py	SVC(C=1.0, kernel='rbf', gamma='scale', probability=True, random_state=42)	SVM_y_pred.csv
LR.py	LogisticRegression(C=1.0, solver='liblinear', max_iter=1000)	LR_y_pred.csv
RF.py	RandomForestRegressor(n_estimators=100, random_state=42)	RF_y_pred.csv
CNN.py	1D-CNN，AdamW lr=0.001，weight_decay=1e-4，CosineAnnealingLR，BCELoss	需确认完整脚本输出
所有模型默认按正负样本各自前 80% 训练、后 20% 测试，并输出 Accuracy、Precision、Recall、F1、漏报率、误报率。

5.7 FPgrowth.py 参数
参数	默认值/说明
num_classes	5，等间隔分级数
自定义 FP 树 min_support	int(len(train_T) * 0.5) / int(len(train_F) * 0.5)
mlxtend.fpgrowth 的 min_support	0.75
训练/测试比例	前 80% 训练，后 20% 测试
相似度预测阈值	0.6
输出	rule_T.csv、rule_F.csv、test_data_with_lat_lon.csv、similarities_YES.csv、similarities_NO.csv、similarities_end.csv

6. 推荐执行顺序
步骤 0：统一路径和目录
建议先修改各脚本中的硬编码路径，并确保：

FR.py 的 out_raster 与 FR_plot.py、sample_pre.py、Susceptibility_sample_gen.py 使用的 frequency_ratio_rasters 一致。

所有输入文件位于项目根目录或 README 指定的相对路径下。

固定随机种子：

python
import random, numpy as np
random.seed(42)
np.random.seed(42)
CNN 额外设置：

python
import torch
torch.manual_seed(42)
步骤 1：计算单因子频率比
bash
python FR.py
输入：静态因子/*.tif、2009-2025滑坡灾情点-1397.xls。
输出：FR_10strict_bins.csv、FR_10strict_plots/、FR_10strict_rasters/。
若后续脚本读取 frequency_ratio_rasters/，请将输出目录改为该名称，或运行后重命名：

bash
mv FR_10strict_rasters frequency_ratio_rasters
步骤 2：生成综合频率比与阈值分析
bash
python FR_plot.py
输入：frequency_ratio_rasters/*.tif、易发性样本集.csv。
输出：FR_all_sum.tif、frequency_distribution.jpg、cumulative_curves.jpg、threshold_analysis.txt。
若暂无 易发性样本集.csv，先注释精度评估和依赖样本的绘图，仅生成 FR_all_sum.tif。

步骤 3：生成样本并拆分正负样本
bash
python Susceptibility_sample_gen.py
输入：灾害点 Excel、frequency_ratio_rasters/、易发性.tif、FR_all_sum.tif。
输出：易发性样本集R1.csv、frequency_ratio_rasters_class/。
随后拆分为模型所需文件。建议新增 split_samples.py：

python
import pandas as pd

df = pd.read_csv('易发性样本集R1.csv', encoding='gbk')
df[df.iloc[:, 0] == 1].to_csv('易发性样本集正.csv', index=False, encoding='gbk')
df[df.iloc[:, 0] == 0].to_csv('易发性样本集负1.csv', index=False, encoding='gbk')
运行：

bash
python split_samples.py
步骤 4：生成预测样本表
bash
python sample_pre.py
输入：frequency_ratio_rasters/*.tif。
输出：prediction_samples.csv。

步骤 5：因子共线性分析（可选）
bash
python VIF.py
输入：静态因子/*.tif。
输出：VIF分析结果/。根据 VIF 和相关系数矩阵可筛选因子；若筛选因子，后续所有脚本因子列需同步调整。

步骤 6：运行机器学习模型
bash
python SVM.py
python LR.py
python RF.py
# 如已确认 CNN.py 完整
python CNN.py
输入：易发性样本集正.csv、易发性样本集负1.csv、prediction_samples.csv。
输出：各模型预测 CSV 及控制台性能指标。

步骤 7：运行 FP-growth 关联规则
首次运行前，确认 data_pre_new_process.csv 是否存在。若不存在，在 FPgrowth.py 中取消以下两行注释生成一次：

python
data_pre_new_process = process_data(data_pre_new, high_freq_items)
save_processed_data(data_pre_new_process, 'data_pre_new_process.csv')
并暂时注释：

python
data_pre_new_process = pd.read_csv("data_pre_new_process.csv", encoding='utf_8_sig')
生成后可恢复读取方式。然后运行：

bash
python FPgrowth.py
输入：易发性样本集正.csv、易发性样本集负1.csv、prediction_samples.csv、data_pre_new_process.csv。
输出：rule_T.csv、rule_F.csv、test_data_with_lat_lon.csv、similarities_YES.csv、similarities_NO.csv、similarities_end.csv，并打印混淆矩阵和 Accuracy/Precision/Recall/F1/漏报率/误报率。

步骤 8：生成最终易发性栅格
bash
python LS_prediction.py
输入：similarities_end.csv、易发性.tif、行政边界/云南省.shp。
输出：similarities-RU.tif。

7. 复现验证清单
审阅者可依次检查：
FR_10strict_bins.csv 中每个因子是否有 10 个分位区间及对应 FR 值。
FR_all_sum.tif 的投影、范围、NoData 是否与 易发性.tif 一致。
易发性样本集R1.csv 正负样本数量是否符合 n_neg = n_pos / ratio 的设定。
易发性样本集正.csv 与 易发性样本集负1.csv 是否分别只含标签 1 和 0。
prediction_samples.csv 行数是否等于参考栅格像元数，列名是否与正负样本一致。
VIF值.csv 是否输出各因子 VIF。
各模型控制台是否输出混淆矩阵和性能指标；预测 CSV 行数是否等于 prediction_samples.csv。
FPgrowth.py 是否输出 similarities_end.csv，测试集性能指标是否合理。
similarities-RU.tif 是否按行政边界裁剪，NoData 是否为 -255。


Due to privacy concerns, the landslide disaster sample data cannot be publicly released. If needed, please contact the corresponding author to obtain de-identified sample data.
Email:235001015@csu.edu.cn
