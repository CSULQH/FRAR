# -*- coding = utf-8 -*-
# @Time: 2024/12/17
# @Author: Qinghao Liu
# @File: sample_pre.py
# @Software: PyCharm
# @Email: 1580748414@qq.com

import os
import pandas as pd
import numpy as np
from osgeo import gdal, osr
from pyproj import Transformer
from pyproj import CRS

def create_prediction_samples(factors_path):
    # 获取文件夹中所有的.tif文件
    tif_files = [f for f in os.listdir(factors_path) if f.endswith('.tif')]

    # 初始化空字典，键为文件名（不包括扩展名）的第一个部分
    data_dict = {}
    for f in tif_files:
        base_name = os.path.splitext(f)[0].split('_')[0]
        data_dict[base_name] = []

    # 读取第一个tif文件获取地理参考
    first_file_name = tif_files[0]
    dataset = gdal.Open(os.path.join(factors_path, first_file_name))
    geotransform = dataset.GetGeoTransform()

    # 计算经纬度转换关系
    x_min, lon_step = geotransform[0], geotransform[1]
    y_max, lat_step = geotransform[3], geotransform[5]

    # 初始化经纬度数组
    num_rows, num_cols = dataset.RasterYSize, dataset.RasterXSize
    lons = np.linspace(x_min + lon_step / 2, x_min + lon_step * num_cols - lon_step / 2, num_cols)
    lats = np.linspace(y_max + lat_step / 2, y_max + lat_step * num_rows - lat_step / 2, num_rows)
    # 创建网格坐标
    y_grid, x_grid = np.meshgrid(lons, lats)

    # 预创建Transformer对象
    crs_input = CRS.from_epsg(4543)  # CGCS2000 / 102E3 degree GK
    crs_output = CRS.from_epsg(4326)  # WGS84
    transformer = Transformer.from_crs(crs_input, crs_output)

    # 向量化坐标转换
    lat_grid, lon_grid  = transformer.transform(x_grid, y_grid)

    # 读取每个tif文件
    for file_name in tif_files:
        file_path = os.path.join(factors_path, file_name)
        dataset = gdal.Open(file_path)
        band = dataset.GetRasterBand(1)
        array = band.ReadAsArray()

        base_name = os.path.splitext(file_name)[0].split('_')[0]
        data_dict[base_name].extend(array.flatten())

    # 创建"灾害（隐患点）"列
    hazard_points = np.ones(num_rows * num_cols)

    # 转换为DataFrame
    data = pd.DataFrame(data_dict)

    # 插入坐标列
    data.insert(0, '灾害（隐患点）', hazard_points)
    data.insert(1, '经度', lon_grid.flatten())
    data.insert(2, '纬度', lat_grid.flatten())
    return data


if __name__ == "__main__":
    # 更新路径到新的frequency_ratio_rasters_class目录
    # factors_path = r"E:\实验代码\pyGAT-master\FP-growth\frequency_ratio_rasters_class"
    factors_path = r"E:\实验代码\pyGAT-master\FP-growth\frequency_ratio_rasters"
    # 生成并保存数据
    data = create_prediction_samples(factors_path)

    # 保存为CSV文件
    data.to_csv("prediction_samples.csv", index=False, encoding='gbk')