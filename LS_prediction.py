# -*- coding = utf-8 -*- 
# @Time: 2025/1/2 
# @Author: Qinghao Liu
# @File: LS_prediction.py
# @Software: PyCharm
# @Email: 1580748414@qq.com

from osgeo import gdal
import numpy as np
import pandas as pd
import os

def save_similarities_as_tif(similarities, ori_filename, reference_filename):
    # 打开参考的TIFF文件，以获取其地理变换和投影信息
    ref_dataset = gdal.Open(reference_filename)
    ref_geotransform = ref_dataset.GetGeoTransform()
    ref_projection = ref_dataset.GetProjection()
    nXSize = ref_dataset.RasterXSize  # 列数
    nYSize = ref_dataset.RasterYSize  # 行数

    # 创建TIFF文件的驱动
    driver = gdal.GetDriverByName('GTiff')

    # 创建新的TIFF文件
    new_dataset = driver.Create(ori_filename, nXSize, nYSize, 1, gdal.GDT_Float32)

    # 设置新的TIFF文件的地理变换和投影信息
    new_dataset.SetGeoTransform(ref_geotransform)
    new_dataset.SetProjection(ref_projection)

    # 将similarities数组reshape成与参考TIFF文件一致的形状，并写入新的TIFF文件的第一个波段
    similarities_reshaped = np.reshape(similarities, (nYSize, nXSize))
    new_dataset.GetRasterBand(1).WriteArray(similarities_reshaped)

    # 清理和关闭文件
    new_dataset.FlushCache()
    new_dataset = None
    ref_dataset = None

# 读取similarities.csv文件
similarities_csv_filename = 'similarities_end.csv'
similarities_df = pd.read_csv(similarities_csv_filename, index_col=None)
similarities = similarities_df.values  # 将DataFrame转换为NumPy数组

# 设置初始文件名、输出TIFF文件名和参考TIFF文件名
ori_filename = 'similarities_ori.tif'
reference_filename = '易发性.tif'
save_filename_end = 'similarities.tif'
boundary_shp = '行政边界/云南省.shp'

# 调用函数，保存similarities为TIFF文件
save_similarities_as_tif(similarities, ori_filename, reference_filename)
gdal.Warp(save_filename_end, ori_filename,cutlineDSName=boundary_shp, cropToCutline = False,srcNodata=None,dstNodata=-255)
os.remove(ori_filename)

