# -*- coding = utf-8 -*-
# @Time: 2024/12/17
# @Author: Qinghao Liu
# @File: FPgrowth.py
# @Software: PyCharm
# @Email: 1580748414@qq.com

import time
import pandas as pd
from collections import defaultdict
from mlxtend.frequent_patterns import fpgrowth
import matplotlib.pyplot as plt
from itertools import combinations
import networkx as nx
import numpy as np


start_time = time.time()

feature_labels_prefix = {
    'ndvi': 'A',
    '人类密度': 'B',
    '低等级道路密度': 'C',
    '低等级道路距离': 'D',
    '剖面曲率': 'E',
    '土地利用类型': 'F',
    '土壤类型': 'G',
    '地形起伏度': 'H',
    '坡向': 'I',
    '坡度': 'J',
    '工程地质图': 'K',
    '平面曲率': 'L',
    '年均雨量': 'M',
    '断层密度': 'N',
    '断层距离': 'O',
    '水系距离': 'P',
    '高程': 'Q',
    '高等级道路密度': 'R',
    '高等级道路距离': 'S',
    # 根据实际情况添加其他特征的标签前缀
}

# 等间隔分级函数
def equal_interval_classification(data, num_classes):
    """
    对数据进行等间隔分级
    :param data: 输入数据（一维数组或列表）
    :param num_classes: 分级数目
    :return: 分级阈值列表
    """
    if num_classes < 2:
        raise ValueError("分级数目必须至少为2")
    data = np.array(data)
    min_val = np.min(data)
    max_val = np.max(data)
    interval = (max_val - min_val) / num_classes
    thresholds = [min_val + i * interval for i in range(1, num_classes)]
    return thresholds

# 分级处理函数
def classify_data(data, thresholds):
    """
    根据分级阈值对数据进行分级
    :param data: 输入数据（一维数组或列表）
    :param thresholds: 分级阈值列表
    :return: 分级后的数据（一维数组）
    """
    classified = np.zeros_like(data, dtype=int)
    for i, threshold in enumerate(thresholds):
        classified[data >= threshold] = i + 1
    return classified


# 根据 prediction_samples.csv 计算分级阈值
def calculate_equal_interval_thresholds(file_path, num_classes):
    data = pd.read_csv(file_path, encoding='gbk')
    data = data.fillna(0)
    thresholds = {}
    for col in data.columns[3:]:
        thresholds[col] = equal_interval_classification(data[col], num_classes)
    return thresholds


# 根据分级阈值对数据进行分级
def classify_data_with_thresholds(file_path, thresholds, feature_labels_prefix):
    data = pd.read_csv(file_path, encoding='gbk')
    data = data.fillna(0)
    for col in data.columns[3:]:
        if col in thresholds:
            data[col] = classify_data(data[col], thresholds[col])
        # 对第三列之后的数据进行特征值重命名
        if col in feature_labels_prefix:
            prefix = feature_labels_prefix[col]
            data[col] = data[col].apply(lambda x: f"{prefix}{int(x)}")
    return data


class FPTree:
    def __init__(self):
        self.root = FPNode("root")
        self.header_table = defaultdict(list)

    def add_transaction(self, transaction):
        sorted_transaction = sorted(transaction.items(), key=lambda x: x[1], reverse=True)
        self._add(self.root, sorted_transaction)

    def _add(self, node, transaction):
        current_node = node
        for item, count in transaction:
            found = False
            for child in current_node.children:
                if child.name == item:
                    child.count += count
                    current_node = child
                    found = True
                    break
            if not found:
                new_node = FPNode(item, count)
                current_node.children.append(new_node)
                current_node = new_node
                if item not in self.header_table[0]:
                    self.header_table[0].append(item)
                if item not in self.header_table[count]:
                    self.header_table[count].append(item)
        current_node.count += 1

    def find_frequent_pattern(self, min_support):
        def _find(node, prefix_path, freq_pattern):
            if node.name != "root":
                freq_pattern.append((node.name, node.count))
                prefix_path.append(node.name)
            if node.children:
                for child in node.children:
                    _find(self, child, prefix_path, freq_pattern)
                    prefix_path.pop()
                freq_pattern.pop()
            else:
                prefix_path = None

        def _mine_tree(self, node, min_support, freq_patterns):
            if not node.children:
                return
            for child in node.children:
                freq_patterns[child.name] = freq_patterns.get(child.name, 0) + child.count
                if freq_patterns[child.name] >= min_support:
                    # 这里调用 _find 函数，传入当前节点、路径和频繁模式列表
                    pattern = [(child.name, child.count)]  # 创建一个新的列表来存储当前的频繁模式
                    _find(self, child, [], pattern)  # 传递空的prefix_path和当前的pattern
                _mine_tree(self, child, min_support, freq_patterns)

        def _find(self, node, prefix_path, freq_pattern):
            if node.name != "root":
                freq_pattern.append((node.name, node.count))
                prefix_path.append(node.name)
            if node.children:
                for child in node.children:
                    _find(self, child, prefix_path, freq_pattern)
                    prefix_path.pop()
                freq_pattern.pop()
            else:
                prefix_path = None

        freq_patterns = defaultdict(int)
        _mine_tree(self, self.root, min_support, freq_patterns)
        # 过滤掉不满足最小支持度的项集
        for item in list(freq_patterns.keys()):
            if freq_patterns[item] < min_support:
                del freq_patterns[item]
        return freq_patterns


class FPNode:
    def __init__(self, name, count=1):
        self.name = name
        self.count = count
        self.children = []


def calculate_similarity(data_pre_new_process, frequent_itemsets, high_freq_items):
    """计算相似度，考虑结构相似性参数"""
    # 将频繁项集转换为集合形式，方便后续操作
    high_freq_set = set(high_freq_items)
    # 计算频繁项集的元素出现总次数
    total_itemsets = sum(len(itemset) ** 2 * support for itemset, support in
                         zip(frequent_itemsets['itemsets_list'], frequent_itemsets['support']))
    if total_itemsets == 0:
        raise ValueError("总项集元素出现次数为0，无法计算相似度。")
    similarities = []
    for index, row in data_pre_new_process.iterrows():
        # 获取当前行特征值为1的项
        row_items = set([col for col in row.index if row[col] == 1])
        # 计算结构相似性参数：属于high_freq_items的项数 / 总项数
        if len(row_items) == 0:
            structure_similarity = 0
        else:
            # 计算交集大小
            common_items = row_items.intersection(high_freq_set)
            structure_similarity = len(common_items) / len(row_items)
        # 计算匹配项集的加权支持度，乘以结构相似性参数
        match_count = sum(
            len(itemset) ** 2 * support * structure_similarity
            for itemset, support in zip(frequent_itemsets['itemsets_list'], frequent_itemsets['support'])
            if set(itemset).issubset(row_items)
        )
        similarity = match_count / total_itemsets
        similarities.append(similarity)
    return similarities


def determine_final_similarities(similarities_YES, similarities_NO):
    # 初始化最终相似度列表
    similarities_end = []

    # 遍历 similarities_YES 和 similarities_NO
    for yes, no in zip(similarities_YES, similarities_NO):
        if yes < 0.5 and no <0.5:
            similarities_end.append(yes)
        else:
            similarities_end.append((yes + 1 - no)/2)

    return similarities_end


def save_similarities(similarities, filename):
    """保存相似度DataFrame到CSV文件"""
    similarity_df = pd.DataFrame({'similarity': similarities})
    similarity_df.to_csv(filename, index=False, encoding='utf_8_sig')


def plot_frequent_itemsets(frequent_itemsets, fig_name):
    """三维频繁项集关联图（防节点重叠优化版）"""
    # 创建无向图并添加边
    G = nx.Graph()
    for _, row in frequent_itemsets.iterrows():
        itemset = row['itemsets_list']
        if len(itemset) > 1:
            G.add_edges_from(combinations(itemset, 2))

    if len(G.nodes) == 0:
        print("警告：无有效节点可绘制")
        return

    # 动态布局参数计算
    n_nodes = len(G.nodes())
    base_size = 1800
    k_multiplier = 0.8 + 0.1 * n_nodes ** 0.5  # 智能间距系数

    # 多阶段布局优化
    pos_2d = nx.spring_layout(G,
                              k=k_multiplier,
                              iterations=1000,
                              seed=42,
                              scale=2.0)

    # 将字典布局转换为数组格式
    nodes_list = list(G.nodes())
    pos_array = np.array([pos_2d[node] for node in nodes_list])

    # 标准化布局坐标到[-1,1]区间
    pos_array = nx.rescale_layout(pos_array)  # 正确使用数组输入

    # 重建标准化后的字典布局
    pos_2d = {node: pos_array[i] for i, node in enumerate(nodes_list)}

    # 三维投影参数
    z_scale = 0.2
    pos_3d = {node: (x, y, z_scale * np.random.randn()) for node, (x, y) in pos_2d.items()}

    # 碰撞检测与微调（使用数组操作加速）
    positions = np.array(list(pos_3d.values()))
    for _ in range(10):
        adjusted = False
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                delta = positions[i] - positions[j]
                dist = np.linalg.norm(delta)
                min_dist = 0.15 * (1 + 0.2 * (n_nodes / 20))
                if dist < min_dist:
                    adjust = (min_dist - dist) / dist * 0.5 * delta
                    positions[i] += adjust
                    positions[j] -= adjust
                    adjusted = True
        if not adjusted:
            break

    # 更新最终坐标
    pos_3d = {node: tuple(positions[i]) for i, node in enumerate(G.nodes())}

    # 度中心性计算
    degrees = nx.degree_centrality(G)
    max_degree = max(degrees.values()) if degrees else 1

    # 创建自适应画布
    figsize_factor = max(12, 10 + n_nodes ** 0.7)
    fig = plt.figure(figsize=(figsize_factor, figsize_factor * 0.8))
    ax = fig.add_subplot(111, projection='3d', facecolor='white')

    # 动态可视化参数
    line_width = 2.0 + 2.0 / (1 + 0.1 * n_nodes)
    font_size = 12 - 0.1 * n_nodes
    font_size = max(8, font_size)

    # 绘制边（优化绘制方式）
    for edge in G.edges():
        x = [pos_3d[edge[0]][0], pos_3d[edge[1]][0]]
        y = [pos_3d[edge[0]][1], pos_3d[edge[1]][1]]
        z = [pos_3d[edge[0]][2], pos_3d[edge[1]][2]]
        ax.plot(x, y, z,
                color='#444444',
                linewidth=line_width,
                alpha=0.5,
                solid_capstyle='round',
                zorder=1)

    # 绘制节点（带碰撞检测保障）
    node_plot = ax.scatter(
        *zip(*pos_3d.values() ),
        s=base_size * (1 - 0.02 * n_nodes),
        c=[degrees[node] for node in G.nodes() ],
        cmap=plt.cm.Blues,
        edgecolor='black',
        linewidths=1.5,
        depthshade=True,
        zorder=2
    )

    # 智能标签布局系统
    for node, (x, y, z) in pos_3d.items():
        # 动态偏移参数
        dx, dy = (0.015, 0.01) if n_nodes <= 30 else (0.008, 0.006)

        # 高级颜色对比度计算（考虑人眼敏感度）
        node_color = node_plot.to_rgba(degrees[node])
        luminance = 0.299 * node_color[0] + 0.587 * node_color[1] + 0.114 * node_color[2]
        text_color = 'white' if luminance < 0.6 else 'black'

        # 带背景框的标签（提升可读性）
        ax.text(x + dx, y + dy, z,
                node,
                fontsize=font_size,
                ha='center',
                va='center',
                color=text_color,
                fontweight='bold',
                zorder=3,
                bbox=dict(facecolor=node_color, alpha=0.3, pad=0, edgecolor='none'))

    # 自适应视角设置
    ax.view_init(elev=35 + 5 * (n_nodes > 30), azim=-40 + 10 * (n_nodes > 30))

    # 颜色条设置
    cbar = fig.colorbar(node_plot, ax=ax, shrink=0.6)
    cbar.set_label('Degree Centrality →', fontsize=12)

    # 隐藏坐标轴
    ax.set_axis_off()

    # 保存图像
    plt.savefig(fig_name, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()


def process_data(data, high_freq_items):
    # 提前将数据转换为字符串类型
    data_str = data.astype(str)
    # 初始化结果 DataFrame，所有值为 0，列名为 high_freq_items
    result_df = pd.DataFrame(0, index=data.index, columns=high_freq_items)

    for item in high_freq_items:
        result_df[item] = data_str.apply(lambda row: item in row.values, axis=1).astype(int)
        print(item)
    return result_df


def save_processed_data(data, filename):
    data.to_csv(filename, index=False, encoding='utf_8_sig')


# 使用函数
# 这里假设分级数目为5，可以根据实际情况调整
num_classes = 5

# 计算分级阈值
thresholds = calculate_equal_interval_thresholds('prediction_samples.csv', num_classes)

# 加载并处理数据，应用分级阈值
data_T = classify_data_with_thresholds('易发性样本集正.csv', thresholds, feature_labels_prefix)
data_F = classify_data_with_thresholds('易发性样本集负1.csv', thresholds, feature_labels_prefix)
data_pre = classify_data_with_thresholds('prediction_samples.csv', thresholds, feature_labels_prefix)

# 选取因子数据列
data_T_new = data_T.iloc[:, 3:]
data_F_new = data_F.iloc[:, 3:]
data_pre_new = data_pre.iloc[:, 3:]

# del data_T, data_F, data_pre
# 划分训练集和测试集（前80%作为训练集，后20%作为测试集）
train_T = data_T_new.iloc[:int(len(data_T_new) * 0.8)]
test_T = data_T_new.iloc[int(len(data_T_new) * 0.8):]
train_F = data_F_new.iloc[:int(len(data_F_new) * 0.8)]
test_F = data_F_new.iloc[int(len(data_F_new) * 0.8):]

# 构建正样本FP树
fptree = FPTree()
columns_to_rank = train_T.columns.tolist()  # 使用训练集列名
for index, row in train_T.iterrows():  # 使用训练集数据
    transaction = {row[col]: 1 for col in columns_to_rank}  # 将列表转换为字典
    fptree.add_transaction(transaction)
# 设置最小支持度阈值
min_support = int(len(train_T) * 0.5)
# 挖掘频繁项集
frequent_patterns = fptree.find_frequent_pattern(min_support)
# 保存频繁模式
frequent_patterns_df = pd.DataFrame(frequent_patterns.items(), columns=['Item', 'Frequency'])
# frequent_patterns_df.to_csv('frequent_patterns_T.csv', index=False)
# 按频率从高到低排序
frequent_patterns_df = frequent_patterns_df.sort_values(by='Frequency', ascending=False).reset_index(drop=True)
# 获取高频率元素的列名
high_freq_items_T = frequent_patterns_df['Item'].values

# 构建负样本FP树
fptree = FPTree()
columns_to_rank = train_F.columns.tolist()  # 使用训练集列名
for index, row in train_F.iterrows():  # 使用训练集数据
    transaction = {row[col]: 1 for col in columns_to_rank}  # 将列表转换为字典
    fptree.add_transaction(transaction)
# 挖掘频繁项集
frequent_patterns = fptree.find_frequent_pattern(min_support)
# 保存频繁模式
frequent_patterns_df = pd.DataFrame(frequent_patterns.items(), columns=['Item', 'Frequency'])
# frequent_patterns_df.to_csv('frequent_patterns_F.csv', index=False)
# 按频率从高到低排序
frequent_patterns_df = frequent_patterns_df.sort_values(by='Frequency', ascending=False).reset_index(drop=True)
# 获取高频率元素的列名
high_freq_items_F = frequent_patterns_df['Item'].values

# 处理数据
data_T_new_process = process_data(train_T, high_freq_items_T)  # 使用训练集数据
data_F_new_process = process_data(train_F, high_freq_items_F)  # 使用训练集数据
high_freq_items = list(set(high_freq_items_T).union(set(high_freq_items_F)))
data_pre_new_process = pd.read_csv("data_pre_new_process.csv", encoding='utf_8_sig')
# data_pre_new_process = process_data(data_pre_new, high_freq_items)
# save_processed_data(data_pre_new_process, 'data_pre_new_process.csv')

# 使用FPgrowth函数
frequent_itemsets_T = fpgrowth(data_T_new_process, min_support=0.75, use_colnames=True)
frequent_itemsets_T['itemsets_list'] = frequent_itemsets_T['itemsets'].apply(list)
frequent_itemsets_F = fpgrowth(data_F_new_process, min_support=0.75, use_colnames=True)
frequent_itemsets_F['itemsets_list'] = frequent_itemsets_F['itemsets'].apply(list)

# 如果 itemsets_list 列中的数据是集合，可以转换为元组
frequent_itemsets_T['itemsets_list'] = frequent_itemsets_T['itemsets_list'].apply(lambda x: tuple(x))
frequent_itemsets_F['itemsets_list'] = frequent_itemsets_F['itemsets_list'].apply(lambda x: tuple(x))

# 将第三列 itemsets_list 转换为集合
set_T = set(frequent_itemsets_T['itemsets_list'])
set_F = set(frequent_itemsets_F['itemsets_list'])

# 计算交集
common_itemsets = set_T.intersection(set_F)
# 找出交集中长度为1的规则项
single_item_common = {item for itemset in common_itemsets for item in itemset if len(itemset) == 1}
# 将single_item_common转换为集合，以便快速查找
single_item_common_set = set(single_item_common)

# 过滤掉 frequent_itemsets_T 中与交集相关的行
frequent_itemsets_T_filtered = frequent_itemsets_T[~frequent_itemsets_T['itemsets_list'].isin(common_itemsets)]

# 应用函数并过滤掉长度 <=1 的规则项
frequent_itemsets_T_filtered = frequent_itemsets_T_filtered[
    frequent_itemsets_T_filtered['itemsets_list'].apply(lambda x: len(x) > 1)]  # 仅保留长度 >1 的规则项

# 去重
frequent_itemsets_T_filtered = frequent_itemsets_T_filtered.drop_duplicates(subset='itemsets_list')
# 重置索引
frequent_itemsets_T_filtered.reset_index(drop=True, inplace=True)

# 对 frequent_itemsets_F 进行同样的处理
frequent_itemsets_F_filtered = frequent_itemsets_F[~frequent_itemsets_F['itemsets_list'].isin(common_itemsets)]

# 应用函数并过滤掉长度 <=1 的规则项
frequent_itemsets_F_filtered = frequent_itemsets_F_filtered[
    frequent_itemsets_F_filtered['itemsets_list'].apply(lambda x: len(x) > 1)]  # 仅保留长度 >1 的规则项

# 去重
frequent_itemsets_F_filtered = frequent_itemsets_F_filtered.drop_duplicates(subset='itemsets_list')
# 重置索引
frequent_itemsets_F_filtered.reset_index(drop=True, inplace=True)

# 保存关联规则
frequent_itemsets_T_filtered.to_csv('rule_T.csv', index=False, encoding='utf_8_sig')
frequent_itemsets_F_filtered.to_csv('rule_F.csv', index=False, encoding='utf_8_sig')

# 分别从原始数据中末尾采样20%（保持类别平衡）
test_T_process = process_data(test_T, high_freq_items_T)
test_F_process = process_data(test_F, high_freq_items_F)

# 提取经纬度数据
test_T_lat_lon = data_T.iloc[int(len(data_T) * 0.8):, [1, 2]]  # 第二和第三列是经度和纬度
test_F_lat_lon = data_F.iloc[int(len(data_F) * 0.8):, [1, 2]]

# 将经纬度数据与test_T_process和test_F_process合并
test_T_process = pd.concat([test_T_process.reset_index(drop=True), test_T_lat_lon.reset_index(drop=True)], axis=1)
test_F_process = pd.concat([test_F_process.reset_index(drop=True), test_F_lat_lon.reset_index(drop=True)], axis=1)

# 添加标签并合并
test_T_process['label'] = 1  # 正样本标签
test_F_process['label'] = 0  # 负样本标签
test_data = pd.concat([test_T_process, test_F_process], axis=0)

# 计算相似度
similarities_yes = calculate_similarity(test_data.drop('label', axis=1), frequent_itemsets_T_filtered, high_freq_items_T)
similarities_no = calculate_similarity(test_data.drop('label', axis=1), frequent_itemsets_F_filtered, high_freq_items_F)
similarities = determine_final_similarities(similarities_yes, similarities_no)
# similarities = similarities_yes
# 将相似度添加到sampled_data中
test_data['similarity'] = similarities
# 统计准确率
# 相似度计算概率以0.6为判断阈值，按照等间隔分级设定0.6是高易发与中易发的分界点
test_data['pred'] = test_data['similarity'].apply(lambda x: 1 if x >= 0.6 else 0)

# 保存test_data为CSV文件
test_data.to_csv('test_data_with_lat_lon.csv', index=False, encoding='utf_8_sig')

# 计算混淆矩阵
TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]

# 计算核心指标
precision = TP / (TP + FP) if (TP + FP) > 0 else 0
recall = TP / (TP + FN) if (TP + FN) > 0 else 0
f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

# 输出诊断报告
print(f"[类别分布] 正样本: {len(test_T_process)}, 负样本: {len(test_F_process)}")
print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
print("----- 性能指标 -----")
print(f"准确率 (Accuracy): {(TP + TN) / (TP + FP + TN + FN):.2%}")
print(f"精确率 (Precision): {precision:.2%}")
print(f"召回率 (Recall): {recall:.2%}")
print(f"F1 Score: {f1_score:.2%}")
print(f"漏报率 (Miss Rate): {FN / (TP + FN):.2%}")
print(f"误报率 (False Alarm): {FP / (FP + TN):.2%}")

# 计算相似度
# similarities_YES = calculate_similarity(data_pre_new_process, frequent_itemsets_T_filtered, high_freq_items_T)
# # save_similarities(similarities_YES, 'similarities_YES.csv')
# similarities_NO = calculate_similarity(data_pre_new_process, frequent_itemsets_F_filtered, high_freq_items_F)
# # save_similarities(similarities_NO, 'similarities_NO.csv')
# similarities_end = determine_final_similarities(similarities_YES, similarities_NO)
# # similarities_end = similarities_YES
# save_similarities(similarities_end, 'similarities_end.csv')

# 绘制关联图结构
# plot_frequent_itemsets(frequent_itemsets_T_filtered, "关联规则图结构-发灾.png")
# plot_frequent_itemsets(frequent_itemsets_F_filtered, "关联规则图结构-不发灾.png")


end_time = time.time()
execution_time = end_time - start_time
print(execution_time)