# -*- coding = utf-8 -*- 
# @Time: 2025/2/28 
# @Author: Qinghao Liu
# @File: VIF.py
# @Software: PyCharm
# @Email: 1580748414@qq.com

import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt
from osgeo import gdal, osr
from pyproj import Transformer, CRS
from statsmodels.stats.outliers_influence import variance_inflation_factor

# 设置 Matplotlib 全局字体
matplotlib.rcParams['font.family'] = 'SimHei'
matplotlib.rcParams['font.size'] = 12
matplotlib.rcParams['axes.unicode_minus'] = False

# 设置工作路径
path = r"E:\实验代码\pyGAT-master\FP-growth\静态因子"
tif_files = [f for f in os.listdir(path) if f.endswith('.tif')]

# 检查文件数量
if not tif_files:
    raise ValueError("路径下未找到TIF文件")

# 读取参考文件元数据
ref_ds = gdal.Open(os.path.join(path, tif_files[0]))
ref_proj = ref_ds.GetProjection()
ref_geotrans = ref_ds.GetGeoTransform()
cols, rows = ref_ds.RasterXSize, ref_ds.RasterYSize
ref_band = ref_ds.GetRasterBand(1)
ref_nodata = ref_band.GetNoDataValue() or 0

# 创建空间索引DataFrame
index = pd.MultiIndex.from_product([range(rows), range(cols)], names=['row', 'col'])
master_df = pd.DataFrame(index=index)


def process_tif(tif_path):
    """处理单个TIFF文件，返回带空间索引的Series"""
    ds = gdal.Open(tif_path)
    if not ds: return None

    # 投影一致性处理
    if ds.GetProjection() != ref_proj:
        ds = gdal.Warp('', ds, format='MEM',
                       dstSRS=ref_proj,
                       xRes=ref_geotrans[1],
                       yRes=abs(ref_geotrans[5]),
                       outputBounds=(ref_geotrans[0],
                                     ref_geotrans[3] + rows * ref_geotrans[5],
                                     ref_geotrans[0] + cols * ref_geotrans[1],
                                     ref_geotrans[3]))

    array = ds.GetRasterBand(1).ReadAsArray()
    series = pd.Series(array.flatten(), index=master_df.index, name=os.path.basename(tif_path))
    series.replace(ref_nodata, np.nan, inplace=True)
    return series


# 并行处理所有TIFF文件
for tif in tif_files:
    series = process_tif(os.path.join(path, tif))
    if series is not None:
        master_df = master_df.join(series, how='left')

# 数据清洗
master_df = master_df.dropna(how='any')
print(f"有效样本量: {len(master_df):,}")

# 计算统计指标
corr_matrix = master_df.corr()
vif_data = pd.DataFrame({
    "Variable": corr_matrix.columns,
    "VIF": [variance_inflation_factor(master_df.values, i)
            for i in range(master_df.shape[1])]
})

# 可视化输出
plt.figure(figsize=(14, 10))
sns.heatmap(corr_matrix.round(2), annot=True, cmap='coolwarm',
            square=True, cbar_kws={'shrink': 0.8})
plt.title("空间对齐后的因子相关系数矩阵", pad=20)

# 结果保存
output_path = r"E:\实验代码\pyGAT-master\FP-growth\VIF分析结果"
os.makedirs(output_path, exist_ok=True)

plt.savefig(os.path.join(output_path, "空间对齐热力图.png"),
            dpi=300, bbox_inches='tight')
corr_matrix.to_csv(os.path.join(output_path, "相关系数矩阵.csv"),
                   encoding='utf-8-sig')
vif_data.to_csv(os.path.join(output_path, "VIF值.csv"),
                index=False, encoding='utf-8-sig')

plt.show()
print(f"分析结果已保存至：{output_path}")