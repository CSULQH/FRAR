# -*- coding = utf-8 -*- 
# @Time: 2025/5/28
# @Author: Qinghao Liu
# @File: CNN.py
# @Software: PyCharm
import torch
import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.preprocessing import StandardScaler


# 数据预处理模块
class LandslideDataset(Dataset):
    def __init__(self, pos_file, neg_file):
        # 分别读取正负样本文件
        self.pos_df = pd.read_csv(pos_file, encoding='gbk')
        self.neg_df = pd.read_csv(neg_file, encoding='gbk')

        # 特征列和标签列
        self.feature_columns = self.pos_df.columns[3:]  # 假设特征从第4列开始
        if len(self.feature_columns) != 19:
            raise ValueError(f"特征列数量不正确，应为19个，实际为{len(self.feature_columns)}个")
        self.label_column = 'label'

        # 添加标签列
        self.pos_df[self.label_column] = 1  # 正样本标签为1
        self.neg_df[self.label_column] = 0  # 负样本标签为0

        # 特征标准化前填充空值
        self.pos_df[self.feature_columns] = self.pos_df[self.feature_columns].fillna(0)
        self.neg_df[self.feature_columns] = self.neg_df[self.feature_columns].fillna(0)

        # 特征标准化
        self.scaler = StandardScaler()
        self.pos_df[self.feature_columns] = self.scaler.fit_transform(self.pos_df[self.feature_columns])
        self.neg_df[self.feature_columns] = self.scaler.transform(self.neg_df[self.feature_columns])

        # 合并数据
        self.df = pd.concat([self.pos_df, self.neg_df], ignore_index=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # 获取特征和标签
        features = self.df.loc[idx, self.feature_columns].values
        label = self.df.loc[idx, self.label_column]

        # 转换为张量
        return torch.tensor(features, dtype=torch.float32), torch.tensor(label, dtype=torch.float32)


# 修正后的1维CNN模型架构
class CNNGeological(torch.nn.Module):
    def __init__(self, input_channels=19):
        super().__init__()
        # 修正卷积层，确保输出尺寸合理
        self.conv1 = torch.nn.Conv1d(
            in_channels=1,
            out_channels=64,
            kernel_size=3,
            padding=1
        )
        self.conv2 = torch.nn.Conv1d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            padding=1
        )
        self.conv3 = torch.nn.Conv1d(
            in_channels=128,
            out_channels=256,
            kernel_size=3,
            padding=1
        )
        self.pool = torch.nn.MaxPool1d(kernel_size=2)
        self.fc1 = torch.nn.Linear(256 * (input_channels // 8), 128)
        self.fc2 = torch.nn.Linear(128, 1)
        self.dropout = torch.nn.Dropout(0.5)
        self.sigmoid = torch.nn.Sigmoid()

    def forward(self, x):
        # 输入形状: (batch_size, input_channels)
        x = x.unsqueeze(1)  # 添加通道维度: (batch_size, 1, input_channels)

        # 卷积和池化
        x = self.conv1(x)
        x = torch.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = torch.relu(x)
        x = self.pool(x)

        x = self.conv3(x)
        x = torch.relu(x)
        x = self.pool(x)

        # 展平
        x = x.view(x.size(0), -1)

        # 全连接层
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.sigmoid(x)

        return x


# 训练与评估模块
class Trainer:
    def __init__(self, model, train_loader, test_loader):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=50, eta_min=1e-5)
        self.criterion = torch.nn.BCELoss()

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        for batch in self.train_loader:
            inputs, labels = batch
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs.squeeze(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        y_true, y_pred = [], []
        for batch in self.test_loader:
            inputs, labels = batch
            preds = self.model(inputs).squeeze()
            y_true.extend(labels.tolist())
            y_pred.extend(preds.tolist())

        y_pred = np.nan_to_num(y_pred, nan=0).clip(0, 1)
        y_pred_binary = (np.array(y_pred) > 0.5).astype(int)
        self._generate_diagnostic_report(y_true, y_pred_binary, y_pred)

        return {
            'auc': roc_auc_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else 0.5,
            'f1': f1_score(y_true, y_pred_binary),
            'val_loss': self.criterion(torch.tensor(y_pred, dtype=torch.float).squeeze(),
                                       torch.tensor(y_true, dtype=torch.float).squeeze()).item()
        }

    def _generate_diagnostic_report(self, y_true, y_pred_binary, y_pred):
        test_data = pd.DataFrame({'label': y_true, 'pred': y_pred_binary, 'prob': y_pred})
        TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
        FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
        TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
        FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (TP + TN) / len(test_data)

        print(
            f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
        print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
        print("----- 性能指标 -----")
        print(f"准确率 (Accuracy): {accuracy:.2%}")
        print(f"精确率 (Precision): {precision:.2%}")
        print(f"召回率 (Recall): {recall:.2%}")
        print(f"F1 Score: {f1:.2%}")
        print(f"漏报率 (Miss Rate): {FN / (TP + FN):.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
        print(f"误报率 (False Alarm): {FP / (FP + TN):.2%}" if (FP + TN) > 0 else "误报率: 0.00%")


# 主程序
if __name__ == "__main__":
    # 初始化数据集
    dataset = LandslideDataset(
        pos_file="易发性样本集正.csv",
        neg_file="易发性样本集负.csv"
    )

    # 数据分割
    train_size = int(0.8 * len(dataset))
    train_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, len(dataset) - train_size]
    )

    # 数据加载器
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32)

    # 模型训练
    model = CNNGeological()
    trainer = Trainer(model, train_loader, test_loader)

    # 训练过程
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience = 10
    trigger_times = 0
    best_model_path = "best_cnn_landslide.pth"

    for epoch in range(200):
        loss = trainer.train_epoch()
        metrics = trainer.evaluate()
        train_losses.append(loss)
        val_losses.append(metrics['val_loss'])
        trainer.scheduler.step(metrics['val_loss'])

        print(f"Epoch {epoch:02d} | "
              f"Loss: {loss:.4f} | "
              f"Val Loss: {metrics['val_loss']:.4f} | "
              f"AUC: {metrics['auc']:.4f} | "
              f"F1: {metrics['f1']:.4f}")

        # 早停机制
        if metrics['val_loss'] < best_val_loss:
            best_val_loss = metrics['val_loss']
            trigger_times = 0
            torch.save(model.state_dict(), best_model_path)
            print("保存最佳模型")
        else:
            trigger_times += 1
            if trigger_times >= patience:
                print("Early stopping!")
                break

    # 绘制损失曲线
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Training and Validation Loss Curves')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_validation_loss_CNN.png')
    plt.close()

    # 加载最佳模型
    model.load_state_dict(torch.load(best_model_path))
    print("加载最佳模型完成")


    # 预测功能
    def predict_on_file(file_path, output_path, batch_size=64):
        df = pd.read_csv(file_path, encoding='gbk')

        # 确保特征列一致
        if not all(df.columns[3:] == dataset.feature_columns):
            raise ValueError("预测数据的特征列与训练数据不一致")

        # 标准化前填充空值
        df[dataset.feature_columns] = df[dataset.feature_columns].fillna(0)

        # 标准化
        df[dataset.feature_columns] = dataset.scaler.transform(df[dataset.feature_columns])

        model.eval()
        similarities = []

        with torch.no_grad():
            # 逐条预测
            for idx in range(len(df)):
                features = df.loc[idx, dataset.feature_columns].values
                inputs = torch.tensor(features, dtype=torch.float32).unsqueeze(0)  # 添加批次维度
                pred = model(inputs).item()
                similarities.append(pred)

        # 保存结果
        pd.DataFrame(similarities, columns=['similarity']).to_csv(output_path, index=False)
        print(f'预测结果已保存至{output_path}')


    t1 = time.time()
    # 预测并保存结果
    predict_on_file('prediction_samples.csv', 'CNN_similarities_end.csv')
    t2 = time.time()
    print(f'预测过程耗时: {t2 - t1:.2f}秒')