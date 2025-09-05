# -*- coding = utf-8 -*-
# @Time: 2025/1/16
# @Author: Qinghao Liu
# @File: RF.py
# @Software: PyCharm
# @Email: 1580748414@qq.com

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, roc_auc_score
import numpy as np

# 读取正负样本文件
data_positive = pd.read_csv('易发性样本集正.csv', encoding='gbk')
data_negative = pd.read_csv('易发性样本集负1.csv', encoding='gbk')

# 分别从正负样本中选取前80%作为训练集，后20%作为测试集
train_positive = data_positive.head(int(len(data_positive) * 0.8))
test_positive = data_positive.tail(len(data_positive) - len(train_positive))

train_negative = data_negative.head(int(len(data_negative) * 0.8))
test_negative = data_negative.tail(len(data_negative) - len(train_negative))

# 合并正负样本的训练集和测试集
X_train_positive = train_positive.iloc[:, 3:].values
X_train_negative = train_negative.iloc[:, 3:].values
X_train = np.vstack([X_train_positive, X_train_negative])

y_train_positive = train_positive.iloc[:, 0].values
y_train_negative = train_negative.iloc[:, 0].values
y_train = np.hstack([y_train_positive, y_train_negative])

X_test_positive = test_positive.iloc[:, 3:].values
X_test_negative = test_negative.iloc[:, 3:].values
X_test = np.vstack([X_test_positive, X_test_negative])

y_test_positive = test_positive.iloc[:, 0].values
y_test_negative = test_negative.iloc[:, 0].values
y_test = np.hstack([y_test_positive, y_test_negative])

# 对数值型特征进行标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 初始化随机森林回归模型
rf_regressor = RandomForestRegressor(n_estimators=100, random_state=42)

# 训练模型
rf_regressor.fit(X_train_scaled, y_train)

# 在测试集上进行预测
y_pred_test = rf_regressor.predict(X_test_scaled)

# 将预测值转换为二分类标签（0 或 1），使用 0.5 作为阈值
y_pred_labels = (y_pred_test >= 0.5).astype(int)

# 创建测试数据集，包含预测标签和真实标签
test_data = pd.DataFrame({
    'pred': y_pred_labels,
    'label': y_test
})

# 计算混淆矩阵
TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]

# 计算核心指标
precision = TP / (TP + FP) if (TP + FP) > 0 else 0
recall = TP / (TP + FN) if (TP + FN) > 0 else 0
f1_score_manual = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

# 输出诊断报告
print(f"[类别分布] 正样本: {len(test_positive)}, 负样本: {len(test_negative)}")
print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
print("----- 性能指标 -----")
print(f"准确率 (Accuracy): {(TP + TN) / (TP + FP + TN + FN):.2%}")
print(f"精确率 (Precision): {precision:.2%}")
print(f"召回率 (Recall): {recall:.2%}")
print(f"F1 Score: {f1_score_manual:.2%}")
print(f"漏报率 (Miss Rate): {FN / (TP + FN):.2%}")
print(f"误报率 (False Alarm): {FP / (FP + TN):.2%}")

# 读取预测样本
prediction_samples = pd.read_csv('prediction_samples.csv', encoding='gbk')
x_pred = prediction_samples.iloc[:, 3:].values

# 将所有小于0的值设置为0
x_pred = np.clip(x_pred, a_min=0, a_max=None)

# 对预测样本进行标准化
x_pred_scaled = scaler.transform(x_pred)

# 进行预测
y_pred = rf_regressor.predict(x_pred_scaled)

# 保存预测结果
def save_y_pred(y_pred, file_path):
    pd.DataFrame(y_pred, columns=['Predicted_Value']).to_csv(file_path, index=False)

# 保存预测结果到CSV文件
save_y_pred(y_pred, 'RF_y_pred.csv')