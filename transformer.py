# -*- coding = utf-8 -*-
# @Time: 2025/1/16
# @Author: Qinghao Liu
# @File: transformer.py
# @Software: PyCharm
# @Email: 1580748414@qq.com

import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import time
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import StepLR
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, roc_auc_score, f1_score

# 检查GPU可用性
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 加载数据
def load_data(file_path):
    data = pd.read_csv(file_path, encoding='gbk')
    return data

# 数据预处理
def preprocess_data(data, scaler=None):
    y = data.iloc[:, 0].values  # 确保y是一维数组
    X = data.iloc[:, 3:].values
    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)
    X_scaled = np.nan_to_num(X_scaled)  # 处理NaN值
    return X_scaled, y, scaler  # 返回X_scaled, y, 和scaler

# 位置编码模块
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]

# Transformer模型
class TransformerModel(nn.Module):
    def __init__(self, input_dim, output_dim, d_model=128, nhead=4, num_layers=2, dropout=0.1):
        super(TransformerModel, self).__init__()
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layers = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        self.fc = nn.Linear(d_model, output_dim)
        self.dropout = nn.Dropout(dropout)

        # 初始化模型参数
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src):
        # src: (batch_size, sequence_length, input_dim)
        src = src.permute(1, 0, 2)  # (sequence_length, batch_size, input_dim)
        src = self.embedding(src)
        src = self.pos_encoder(src)  # 应用位置编码
        src = self.dropout(src)
        output = self.transformer_encoder(src)
        output = output.permute(1, 0, 2)  # (batch_size, sequence_length, d_model)
        output = output.mean(dim=1)  # (batch_size, d_model)
        output = self.fc(output)
        return output

# 训练模型
class Trainer:
    def __init__(self, model, train_loader, test_loader):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005, weight_decay=0.01)
        self.scheduler = StepLR(self.optimizer, step_size=20, gamma=0.1)
        self.criterion = nn.CrossEntropyLoss()

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        for inputs, targets in self.train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        y_true = []
        y_pred = []
        y_prob = []
        total_loss = 0
        for inputs, targets in self.test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            total_loss += loss.item()
            probabilities = F.softmax(outputs, dim=1).cpu().numpy()
            predicted = torch.argmax(outputs, dim=1).cpu().numpy()
            y_true.extend(targets.cpu().numpy())
            y_pred.extend(predicted)
            y_prob.extend(probabilities[:, 1])
        test_loss = total_loss / len(self.test_loader)
        self._generate_diagnostic_report(y_true, y_pred, y_prob)
        return {
            'auc': roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5,
            'f1': f1_score(y_true, y_pred),
            'val_loss': test_loss
        }

    def _generate_diagnostic_report(self, y_true, y_pred, y_prob):
        test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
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

# 主函数
if __name__ == "__main__":
    # 初始化数据集
    pos_data = load_data("易发性样本集正.csv")
    neg_data = load_data("易发性样本集负.csv")

    # 数据预处理
    X_pos_scaled, y_pos, pos_scaler = preprocess_data(pos_data)
    X_neg_scaled, y_neg, neg_scaler = preprocess_data(neg_data, pos_scaler)

    # 计算划分索引
    pos_split = int(0.8 * len(pos_data))
    neg_split = int(0.8 * len(neg_data))

    # 划分训练集和测试集
    X_train_pos, X_test_pos = X_pos_scaled[:pos_split], X_pos_scaled[pos_split:]
    y_train_pos, y_test_pos = y_pos[:pos_split], y_pos[pos_split:]

    X_train_neg, X_test_neg = X_neg_scaled[:neg_split], X_neg_scaled[neg_split:]
    y_train_neg, y_test_neg = y_neg[:neg_split], y_neg[neg_split:]

    # 合并正负样本
    X_train = np.vstack([X_train_pos, X_train_neg])
    X_test = np.vstack([X_test_pos, X_test_neg])
    y_train = np.concatenate([y_train_pos, y_train_neg])
    y_test = np.concatenate([y_test_pos, y_test_neg])

    # 转换为Tensor
    train_data = TensorDataset(torch.tensor(X_train, dtype=torch.float32).unsqueeze(1), torch.tensor(y_train, dtype=torch.long))
    test_data = TensorDataset(torch.tensor(X_test, dtype=torch.float32).unsqueeze(1), torch.tensor(y_test, dtype=torch.long))

    # 创建DataLoader
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

    # 定义要搜索的参数网格
    param_grid = {
        'd_model': [64],
        'nhead': [2],
        'lr': [5e-5]
    }

    # 保存最佳模型参数和性能
    best_auc = 0.0
    best_params = {}
    best_model_path = "best_transformer_pth"

    # 网格搜索
    for d_model in param_grid['d_model']:
        for nhead in param_grid['nhead']:
            if d_model % nhead != 0:
                continue  # 跳过d_model不能被nhead整除的情况
            for lr in param_grid['lr']:
                # 初始化模型
                input_dim = X_train.shape[1]
                output_dim = 2
                num_layers = 3
                dropout = 0.4

                model = TransformerModel(input_dim, output_dim, d_model, nhead, num_layers, dropout).to(device)

                # 打印当前参数组合
                print("\n当前参数组合:")
                print(f"d_model: {d_model}, nhead: {nhead}, lr: {lr}")

                # 初始化训练器
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
                trainer = Trainer(model, train_loader, test_loader)
                trainer.optimizer = optimizer

                # 训练和评估
                train_losses = []
                val_losses = []
                best_val_loss = float('inf')
                patience = 20
                trigger_times = 0

                for epoch in range(300):
                    loss = trainer.train_epoch()
                    metrics = trainer.evaluate()
                    train_losses.append(loss)
                    val_losses.append(metrics['val_loss'])
                    print(f"Epoch {epoch:02d} | "
                          f"Loss: {loss:.4f} | "
                          f"Val Loss: {metrics['val_loss']:.4f} | "
                          f"AUC: {metrics['auc']:.4f} | "
                          f"F1: {metrics['f1']:.4f}")

                    # 早停机制和保存最佳模型
                    if metrics['val_loss'] < best_val_loss:
                        best_val_loss = metrics['val_loss']
                        trigger_times = 0
                        torch.save(model.state_dict(), best_model_path)
                        print("保存当前参数组合下的最佳模型")
                    else:
                        trigger_times += 1
                        if trigger_times >= patience:
                            print("Early stopping!")
                            break

                # 使用当前参数组合下的最佳模型进行评估
                model.load_state_dict(torch.load(best_model_path))
                metrics = trainer.evaluate()
                print(f"\n当前参数组合下的最佳模型性能:")
                print(f"AUC: {metrics['auc']:.4f}, F1: {metrics['f1']:.4f}")

                # 更新全局最佳模型
                if metrics['auc'] > best_auc:
                    best_auc = metrics['auc']
                    best_params = {
                        'd_model': d_model,
                        'nhead': nhead,
                        'lr': lr
                    }
                    # 可以选择在这里保存全局最佳模型
                    print("更新全局最佳模型!")

    # 输出最佳参数组合
    print("\n最佳参数组合:")
    print(f"d_model: {best_params['d_model']}, nhead: {best_params['nhead']}, lr: {best_params['lr']}")
    print(f"对应的AUC: {best_auc:.4f}")

    # 绘制损失曲线（这里仅绘制最后一个参数组合的损失曲线）
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Training and Validation Loss Curves')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_validation_loss.png')
    plt.close()

    # 加载最佳模型进行预测
    # 这里可以根据best_params重新初始化模型并加载对应的权重
    d_model = best_params['d_model']
    nhead = best_params['nhead']
    lr = best_params['lr']
    input_dim = X_train.shape[1]
    output_dim = 2
    num_layers = 3
    dropout = 0.4
    model = TransformerModel(input_dim, output_dim, d_model, nhead, num_layers, dropout).to(device)
    model.load_state_dict(torch.load(best_model_path))
    print("加载最佳模型完成")

    # 评估预测功能
    def predict_on_file(model, file_path, output_path, scaler):
        df = pd.read_csv(file_path, encoding='gbk')
        if not all(df.columns[3:] == pos_data.columns[3:]):
            if set(df.columns[3:]) == set(pos_data.columns[3:]):
                df = df[pos_data.columns[3:]]
            else:
                raise ValueError("预测数据的特征列与训练数据不一致")
        df[pos_data.columns[3:]] = scaler.transform(df[pos_data.columns[3:]])
        model.eval()
        similarities = []
        with torch.no_grad():
            for _, row in df.iterrows():
                features = torch.tensor(row[pos_data.columns[3:]].values, dtype=torch.float)
                features = features.view(1, 1, -1)
                pred = model(features.to(device))
                probabilities = F.softmax(pred, dim=1)
                similarities.append(probabilities[:, 1].item())
        similarities = np.nan_to_num(similarities, nan=0).clip(0, 1)
        pd.DataFrame(similarities, columns=['similarity']).to_csv(output_path, index=False)
        print(f'预测结果已保存至{output_path}')

    t1 = time.time()
    predict_on_file(model, 'prediction_samples.csv', 'Tran_similarities_end.csv', pos_scaler)
    t2 = time.time()
    print(f'预测过程耗时: {t2-t1:.2f}秒')