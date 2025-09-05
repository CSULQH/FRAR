import numpy as np
import pandas as pd
from osgeo import gdal, osr
import rasterio
import pyproj
import os
import matplotlib
import matplotlib.pyplot as plt

# 设置 Matplotlib 全局字体为支持中文的字体
matplotlib.rcParams['font.family'] = 'SimHei'  # 黑体
matplotlib.rcParams['font.size'] = 12
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def compute_fr(raster_file, landslide_csv, precision, window_width):
    """
    计算改进频率比并返回结果
    :param raster_file: 输入连续因子栅格路径(如坡度)
    :param landslide_csv: 灾害点数据文件路径
    :param precision: 精度设置(小数点后位数)
    :param window_width: 邻域窗口宽度(0-1之间)
    """
    # 1. 读取栅格数据
    with rasterio.open(raster_file) as src:
        raster_array = src.read(1).astype(np.float32)
        transform = src.transform
        nodata = src.nodata
        raster_crs = src.crs

    # 创建有效掩膜(排除NoData)
    valid_mask = (raster_array != nodata) & (~np.isnan(raster_array))
    valid_values = raster_array[valid_mask]

    # 2. 归一化处理
    min_val, max_val = np.min(valid_values), np.max(valid_values)
    normalized = (raster_array - min_val) / (max_val - min_val)
    normalized[~valid_mask] = np.nan  # 无效区域设为NaN

    # 3. 精度处理
    factor = 10 ** precision
    rounded = np.round(normalized * factor) / factor

    # 4. 准备灾害点数据
    df = pd.read_excel(landslide_csv)

    # 创建WGS84到目标坐标系统的Proj4投影对象
    wgs84 = pyproj.CRS("EPSG:4326")
    target_crs = pyproj.CRS(raster_crs)
    transformer = pyproj.Transformer.from_crs(wgs84, target_crs, always_xy=True)

    # 获取灾害点的投影坐标
    LONGITUDE = df['LONGITUDE'].values
    LATITUDE = df['LATITUDE'].values
    x, y = transformer.transform(LONGITUDE, LATITUDE)

    # 初始化灾害点矩阵
    landslide_array = np.zeros_like(raster_array, dtype=np.int32)

    for i in range(len(x)):
        col = int((x[i] - transform[2]) / transform[0])
        row = int((y[i] - transform[5]) / transform[4])
        if 0 <= row < raster_array.shape[0] and 0 <= col < raster_array.shape[1]:
            landslide_array[row, col] += 1

    # 5. 计算全局参数
    cell_area = abs(transform[0] * transform[4])  # 像元面积
    total_area = np.sum(valid_mask) * cell_area  # 研究区总面积
    landslide_total = np.sum(landslide_array[valid_mask])  # 总灾害点数

    # 6. 频率比计算
    fr_list = []
    unique_values = np.unique(rounded[valid_mask])

    for val in unique_values:
        # 计算邻域范围（归一化值）
        lower_norm = max(val - window_width / 2, 0.0)
        upper_norm = min(val + window_width / 2, 1.0)

        # 将归化一值反算为原始属性值
        lower_original = lower_norm * (max_val - min_val) + min_val
        upper_original = upper_norm * (max_val - min_val) + min_val

        # 创建邻域掩膜
        mask = (normalized >= lower_norm) & (normalized < upper_norm) & valid_mask
        total_cells = np.sum(mask)

        if total_cells == 0:
            fr = 0.0
        else:
            # 统计邻域内灾害点
            landslide_count = np.sum(landslide_array[mask])
            # 计算频率比
            fr = (landslide_count / total_cells) / (landslide_total / np.sum(valid_mask))

        # 保存归一化值、原始属性区间和频率比
        fr_list.append({
            "Value": val,
            "Original_Range": f"[{lower_original:.{precision}f}, {upper_original:.{precision}f}]",
            "Frequency_Ratio": round(fr, 4)  # 保留4位小数
        })

    # 返回结果
    return pd.DataFrame(fr_list), raster_array, valid_mask, fr_list, transform, raster_crs


def write_fr_raster(raster_array, valid_mask, fr_list, transform, raster_crs, output_file):
    """
    将频率比写入栅格文件
    """
    # 创建频率比栅格
    fr_raster = np.zeros_like(raster_array, dtype=np.float32)
    fr_raster.fill(np.nan)  # 初始化为NaN

    # 填充频率比值
    for item in fr_list:
        # 获取原始属性值的区间范围
        original_range = item["Original_Range"]
        lower_original, upper_original = map(float, original_range.strip("[]").split(", "))

        # 创建掩膜：检查原始栅格值是否在该区间内
        mask = (raster_array >= lower_original) & (raster_array < upper_original) & valid_mask

        # 将频率比值赋给符合条件的栅格单元
        fr_raster[mask] = item["Frequency_Ratio"]

    # 保存为GeoTIFF文件
    with rasterio.open(
        output_file,
        "w",
        driver="GTiff",
        height=fr_raster.shape[0],
        width=fr_raster.shape[1],
        count=1,
        dtype=fr_raster.dtype,
        crs=raster_crs,
        transform=transform,
        nodata=np.nan
    ) as dst:
        dst.write(fr_raster, 1)

def plot_fr_chart(fr_df, raster_file, precision, window_width, output_folder):
    """
    绘制频率比折线图并保存
    """
    # 提取因子名称
    factor_name = os.path.basename(raster_file).replace(".tif", "")
    title = f"{factor_name}_Precision_{precision}_Window_{window_width:.2f}"

    # 提取数值区间（从字符串区间中提取数值）
    x_values = fr_df.iloc[:, 0].to_numpy()  # 第一列：值
    y_values = fr_df.iloc[:, 2].to_numpy()  # 第三列：频率比值

    # 检查频率比值数目是否满足要求
    expected_count = 10 ** precision + 1  # 根据精度计算期望的频率比值数目
    if len(y_values) != expected_count:
        print(f"Warning: Frequency ratio count for {factor_name} does not meet the expected number ({expected_count}). Skipping plot.")
        return  # 如果不满足数目要求，跳过绘图

    # 绘制折线图
    plt.figure(figsize=(10, 6))

    # 绘制频率比折线
    plt.plot(x_values, y_values, marker="o", markersize=6, label="Frequency Ratio")

    # 添加等值虚线（频率比值等于1）
    plt.axhline(y=1, color="gray", linestyle="--", linewidth=1, label="Frequency Ratio = 1")

    # 填充折线图与等值线之间的区域（仅填充频率比值大于1的部分）
    plt.fill_between(x_values, y_values, 1, where=(y_values > 1), color="lightblue", alpha=0.5, label="Frequency Ratio > 1")

    # 设置图表标题和标签
    plt.title(title, fontsize=14)
    plt.xlabel("属性区间值", fontsize=12)
    plt.ylabel("频率比值", fontsize=12)

    # 设置 X 轴刻度标签为属性区间值
    plt.xticks(x_values, fr_df.iloc[:, 1], rotation=45, ha="right")

    plt.legend()
    plt.tight_layout()

    # 保存图片
    output_path = os.path.join(output_folder, f"{title}.jpg")
    plt.savefig(output_path)
    plt.close()  # 关闭图表，避免内存泄漏


def main():
    # 输入参数设置
    raster_folder = r"E:\实验代码\pyGAT-master\FP-growth\静态因子"
    # landslide_csv = "易发性样本集正.csv"
    landslide_csv = "2009-2025滑坡灾情点-1397.xls"
    precision = 1  # 精度设置
    window_widths = np.arange(0.1, 0.11, 0.02)
    output_csv = "precision_" + str(precision) + "_all_frequency_ratio_results.csv"
    output_folder = "frequency_ratio_plots"  # 图片保存文件夹
    fr_raster_folder = "frequency_ratio_rasters"  # 频率比栅格文件夹

    # 创建图片和栅格文件保存文件夹
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    if not os.path.exists(fr_raster_folder):
        os.makedirs(fr_raster_folder)

    # 获取文件夹下所有 .tif 文件
    raster_files = [os.path.join(raster_folder, f) for f in os.listdir(raster_folder) if f.endswith(".tif")]

    # 初始化结果 DataFrame
    result_df = None

    for raster_file in raster_files:
        print(f"Processing raster file: {os.path.basename(raster_file)}")
        for window_width in window_widths:
            print(f"  Processing window_width: {window_width}")
            fr_df, raster_array, valid_mask, fr_list, transform, raster_crs = compute_fr(raster_file, landslide_csv, precision, window_width)

            # 立即执行绘图函数
            plot_fr_chart(fr_df, raster_file, precision, window_width, output_folder)

            # 写入频率比栅格文件
            factor_name = os.path.basename(raster_file).replace(".tif", "")
            fr_raster_name = f"{factor_name}_Precision_{precision}_Window_{window_width:.2f}_Frequency_Ratio.tif"
            fr_raster_path = os.path.join(fr_raster_folder, fr_raster_name)
            write_fr_raster(raster_array, valid_mask, fr_list, transform, raster_crs, fr_raster_path)

            # 动态生成列名
            cols = {
                "Value": f"Value_{os.path.basename(raster_file)}_{window_width:.2f}",
                "Original_Range": f"Original_Range_{os.path.basename(raster_file)}_{window_width:.2f}",
                "Frequency_Ratio": f"Frequency_Ratio_{os.path.basename(raster_file)}_{window_width:.2f}"
            }

            # 重命名列名
            fr_df.rename(columns=cols, inplace=True)

            if result_df is None:
                result_df = fr_df
            else:
                # 检查是否已经存在对应的列名
                if cols["Value"] in result_df.columns:
                    result_df = pd.merge(result_df, fr_df, on=cols["Value"], how="outer")
                else:
                    result_df = pd.concat([result_df, fr_df], axis=1)

    # 保存结果到 CSV 文件
    result_df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f"Results saved to {output_csv}")


if __name__ == "__main__":
    main()