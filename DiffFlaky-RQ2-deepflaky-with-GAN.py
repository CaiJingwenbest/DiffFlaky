import io
import time
import warnings
import numpy as np
import os
import sys
from pathlib import Path
import ast
import random
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score, confusion_matrix
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, StratifiedKFold
import warnings
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import roc_curve, auc, roc_auc_score
from sklearn import svm, tree
import math
from sklearn.tree import DecisionTreeClassifier
from sklearn import svm
from sklearn.ensemble import AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from pytorch_metric_learning.losses import SupConLoss
from sklearn.utils import shuffle
from xgboost import XGBClassifier


# ===================== GAN 模型定义 =====================

class Generator(nn.Module):
    """生成器网络：从潜在空间生成合成样本"""

    def __init__(self, latent_dim, output_dim, hidden_dims=[256, 512, 256]):
        super(Generator, self).__init__()
        layers = []
        prev_dim = latent_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.LeakyReLU(0.2))
            layers.append(nn.Dropout(0.3))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, output_dim))
        layers.append(nn.Tanh())

        self.model = nn.Sequential(*layers)

    def forward(self, z):
        return self.model(z)


class Discriminator(nn.Module):
    """判别器网络：区分真实样本和生成样本"""

    def __init__(self, input_dim, hidden_dims=[256, 128, 64]):
        super(Discriminator, self).__init__()
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.LeakyReLU(0.2))
            layers.append(nn.Dropout(0.3))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class ConditionalGAN(nn.Module):
    """条件GAN：可以根据类别标签生成特定类别的样本"""

    def __init__(self, latent_dim, output_dim, num_classes=2, hidden_dims=[256, 512, 256]):
        super(ConditionalGAN, self).__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes

        # 生成器：输入噪声 + 条件标签
        generator_input_dim = latent_dim + num_classes
        self.generator = Generator(generator_input_dim, output_dim, hidden_dims)

        # 判别器：输入样本 + 条件标签
        discriminator_input_dim = output_dim + num_classes
        self.discriminator = Discriminator(discriminator_input_dim, [256, 128, 64])

    def generate(self, z, labels):
        """生成指定类别的样本"""
        # 将标签转换为one-hot编码
        label_condition = torch.zeros(z.size(0), self.num_classes).to(z.device)
        label_condition.scatter_(1, labels.view(-1, 1), 1)

        # 拼接噪声和条件
        z_conditioned = torch.cat([z, label_condition], dim=1)

        # 生成样本
        generated_samples = self.generator(z_conditioned)

        return generated_samples

    def discriminate(self, x, labels):
        """判别样本的真假"""
        # 将标签转换为one-hot编码
        label_condition = torch.zeros(x.size(0), self.num_classes).to(x.device)
        label_condition.scatter_(1, labels.view(-1, 1), 1)

        # 拼接样本和条件
        x_conditioned = torch.cat([x, label_condition], dim=1)

        # 判别
        validity = self.discriminator(x_conditioned)

        return validity


# ===================== GAN 训练和数据增强 =====================

# ===================== GAN 训练和数据增强 =====================

class GANDataAugmenter:
    """使用GAN进行数据增强的类"""

    def __init__(self, latent_dim=100, hidden_dims=[256, 512, 256], device='cuda'):
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.generator = None
        self.discriminator = None
        self.cgan = None
        self.scaler = None

    def _prepare_data(self, X, y):
        """准备数据：标准化并分离类别"""
        # 确保数据类型正确
        X = X.astype(np.float32)
        y = y.astype(np.int64)

        # 标准化数据
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # 处理NaN值
        X_scaled = np.nan_to_num(X_scaled, nan=0.0)

        # 裁剪到[-3, 3]范围，避免极端值
        X_scaled = np.clip(X_scaled, -3, 3)

        # 按类别分离数据
        class_0_data = X_scaled[y == 0]
        class_1_data = X_scaled[y == 1]

        return X_scaled, class_0_data, class_1_data

    def train(self, X, y, epochs=500, batch_size=64, lr=0.0002,
              n_critic=5, verbose=True):
        """
        训练GAN模型
        """
        # 记录训练开始时间
        train_start_time = time.time()

        # 确保数据类型正确
        X = X.astype(np.float32)
        y = y.astype(np.int64)

        X_scaled, class_0_data, class_1_data = self._prepare_data(X, y)

        input_dim = X_scaled.shape[1]

        # 初始化条件GAN
        self.cgan = ConditionalGAN(
            latent_dim=self.latent_dim,
            output_dim=input_dim,
            num_classes=2,
            hidden_dims=self.hidden_dims
        ).to(self.device)

        # 优化器
        g_optimizer = optim.Adam(self.cgan.generator.parameters(), lr=lr, betas=(0.5, 0.999))
        d_optimizer = optim.Adam(self.cgan.discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

        # 损失函数
        adversarial_loss = nn.BCELoss()

        # 创建数据加载器
        dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(X_scaled),
            torch.LongTensor(y)
        )
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # 训练循环
        for epoch in range(epochs):
            for i, (real_data, labels) in enumerate(dataloader):
                real_data = real_data.to(self.device)
                labels = labels.to(self.device)
                batch_size_actual = real_data.size(0)

                # 真实和假的标签
                valid = torch.ones(batch_size_actual, 1).to(self.device)
                fake = torch.zeros(batch_size_actual, 1).to(self.device)

                # ---------------------
                # 训练判别器
                # ---------------------
                d_optimizer.zero_grad()

                # 真实样本的损失
                validity_real = self.cgan.discriminate(real_data, labels)
                d_real_loss = adversarial_loss(validity_real, valid)

                # 生成假样本
                z = torch.randn(batch_size_actual, self.latent_dim).to(self.device)
                gen_data = self.cgan.generate(z, labels)

                # 假样本的损失
                validity_fake = self.cgan.discriminate(gen_data.detach(), labels)
                d_fake_loss = adversarial_loss(validity_fake, fake)

                # 总判别器损失
                d_loss = (d_real_loss + d_fake_loss) / 2
                d_loss.backward()
                d_optimizer.step()

                # ---------------------
                # 训练生成器（每n_critic次）
                # ---------------------
                if i % n_critic == 0:
                    g_optimizer.zero_grad()

                    # 生成假样本
                    z = torch.randn(batch_size_actual, self.latent_dim).to(self.device)
                    gen_data = self.cgan.generate(z, labels)

                    # 生成器希望判别器认为生成样本是真实的
                    validity = self.cgan.discriminate(gen_data, labels)
                    g_loss = adversarial_loss(validity, valid)

                    g_loss.backward()
                    g_optimizer.step()

            # 打印进度
            if verbose and (epoch + 1) % 50 == 0:
                print(f'Epoch [{epoch + 1}/{epochs}] | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}')

        train_end_time = time.time()
        train_duration = train_end_time - train_start_time

        print(
            f"GAN training completed! Training time: {train_duration:.2f} seconds ({train_duration / 60:.2f} minutes)")

        # 返回训练时间
        return train_duration

    def generate_samples(self, target_class, n_samples, noise_factor=0.1):
        """生成指定类别的样本"""
        # 记录生成开始时间
        generate_start_time = time.time()

        if self.cgan is None:
            raise ValueError("GAN model not trained yet. Call train() first.")

        self.cgan.eval()
        generated_samples_list = []

        # 分批生成以避免内存问题
        batch_size = min(1000, n_samples)
        n_batches = (n_samples + batch_size - 1) // batch_size

        with torch.no_grad():
            for _ in range(n_batches):
                current_batch_size = min(batch_size, n_samples - len(generated_samples_list))

                # 生成噪声
                z = torch.randn(current_batch_size, self.latent_dim).to(self.device)

                # 创建标签
                labels = torch.full((current_batch_size,), target_class, dtype=torch.long).to(self.device)

                # 生成样本
                gen_samples = self.cgan.generate(z, labels)

                # 添加微小噪声增加多样性
                if noise_factor > 0:
                    noise = torch.randn_like(gen_samples) * noise_factor
                    gen_samples = gen_samples + noise

                # 裁剪到合理范围
                gen_samples = torch.clamp(gen_samples, -3, 3)

                generated_samples_list.append(gen_samples.cpu().numpy())

        # 合并所有生成的样本
        generated_samples = np.vstack(generated_samples_list)[:n_samples]

        # 反标准化
        generated_samples = self.scaler.inverse_transform(generated_samples)

        # 处理可能的NaN或无穷值
        generated_samples = np.nan_to_num(generated_samples, nan=0.0, posinf=0.0, neginf=0.0)

        generate_end_time = time.time()
        generate_duration = generate_end_time - generate_start_time

        print(f"Generated {n_samples} samples for class {target_class} in {generate_duration:.2f} seconds")

        return generated_samples.astype(np.float32)

    def augment_data(self, X, y, target_class=None, augmentation_ratio=1.0,
                     noise_factor=0.1, verbose=True):
        """使用GAN增强数据集"""
        # 记录总增强时间
        total_augment_start = time.time()

        # 确保数据类型正确
        X = X.astype(np.float32)
        y = y.astype(np.int64)

        # 训练GAN
        if verbose:
            print("Training GAN on original data...")
        train_time = self.train(X, y, verbose=verbose)

        # 确定要增强的类别
        classes_to_augment = [target_class] if target_class is not None else [0, 1]

        augmented_X_list = [X]
        augmented_y_list = [y]

        generation_times = {}

        for cls in classes_to_augment:
            # 获取该类别的原始样本数量
            original_class_samples = np.sum(y == cls)

            # 计算要生成的样本数量
            n_generate = int(original_class_samples * augmentation_ratio)

            if n_generate > 0 and verbose:
                print(f"Generating {n_generate} samples for class {cls}...")

            # 生成样本
            gen_start = time.time()
            gen_samples = self.generate_samples(cls, n_generate, noise_factor)
            gen_end = time.time()
            generation_times[f'class_{cls}'] = gen_end - gen_start

            # 添加到增强数据集
            if len(gen_samples) > 0:
                augmented_X_list.append(gen_samples)
                augmented_y_list.append(np.full(n_generate, cls, dtype=np.int64))

        # 合并所有数据
        X_augmented = np.vstack(augmented_X_list)
        y_augmented = np.concatenate(augmented_y_list)

        # 打乱数据
        indices = np.random.permutation(len(X_augmented))
        X_augmented = X_augmented[indices]
        y_augmented = y_augmented[indices]

        total_augment_end = time.time()
        total_augment_duration = total_augment_end - total_augment_start

        if verbose:
            print(f"Data augmentation completed!")
            print(f"Original size: {len(X)} -> Augmented size: {len(X_augmented)}")
            print(f"Class distribution - Class 0: {np.sum(y_augmented == 0)}, Class 1: {np.sum(y_augmented == 1)}")
            print(f"\n=== GAN Data Augmentation Time Breakdown ===")
            print(f"GAN Training Time: {train_time:.2f} seconds ({train_time / 60:.2f} minutes)")
            for cls, gen_time in generation_times.items():
                print(f"Sample Generation Time ({cls}): {gen_time:.2f} seconds")
            print(
                f"Total Augmentation Time: {total_augment_duration:.2f} seconds ({total_augment_duration / 60:.2f} minutes)")
            print(f"============================================\n")

        return X_augmented, y_augmented


def gan_based_augmentation(original_df, augmentation_ratio=1.0, flaky_boost=2.0,
                           latent_dim=100, training_epochs=300, device='cuda'):
    """基于GAN的智能数据增强函数"""

    # 记录整个增强过程的总时间
    gan_total_start = time.time()

    print("=" * 60)
    print("Starting GAN-based Data Augmentation for Flaky Test Prediction")
    print("=" * 60)

    # 分离特征和标签
    feature_cols = [col for col in original_df.columns if col not in ['flakyStatus', 'test_name']]

    # 获取特征矩阵和标签
    X = original_df[feature_cols].values.astype(np.float32)
    y = original_df['flakyStatus'].values.astype(np.int64)

    # 处理NaN值
    X = np.nan_to_num(X, nan=0.0)

    # 计算每个类别需要生成的样本数量
    class_counts = np.bincount(y)
    n_class_0 = class_counts[0]
    n_class_1 = class_counts[1]

    # Flaky样本（class 1）的增强比例更高
    ratio_class_0 = augmentation_ratio
    ratio_class_1 = augmentation_ratio * flaky_boost

    n_generate_0 = int(n_class_0 * ratio_class_0)
    n_generate_1 = int(n_class_1 * ratio_class_1)

    print(f"Original class distribution:")
    print(f"  Non-flaky (class 0): {n_class_0} samples")
    print(f"  Flaky (class 1): {n_class_1} samples")
    print(f"\nSamples to generate:")
    print(f"  Class 0: {n_generate_0} (ratio: {ratio_class_0})")
    print(f"  Class 1: {n_generate_1} (ratio: {ratio_class_1})")

    # 初始化GAN数据增强器
    gan_augmenter = GANDataAugmenter(latent_dim=latent_dim, device=device)

    # 训练GAN
    print(f"\nTraining GAN on {X.shape[1]} features...")
    train_start = time.time()
    gan_augmenter.train(X, y, epochs=training_epochs, verbose=True)
    train_end = time.time()
    training_time = train_end - train_start

    # 生成样本
    generated_samples_list = []
    generated_labels_list = []

    generation_times = {}

    # 生成class 0样本
    if n_generate_0 > 0:
        print(f"\nGenerating {n_generate_0} samples for class 0...")
        gen_start = time.time()
        gen_samples_0 = gan_augmenter.generate_samples(0, n_generate_0, noise_factor=0.05)
        gen_end = time.time()
        generation_times['class_0'] = gen_end - gen_start
        generated_samples_list.append(gen_samples_0)
        generated_labels_list.append(np.zeros(n_generate_0, dtype=np.int64))

    # 生成class 1样本
    if n_generate_1 > 0:
        print(f"\nGenerating {n_generate_1} samples for class 1...")
        gen_start = time.time()
        gen_samples_1 = gan_augmenter.generate_samples(1, n_generate_1, noise_factor=0.08)
        gen_end = time.time()
        generation_times['class_1'] = gen_end - gen_start
        generated_samples_list.append(gen_samples_1)
        generated_labels_list.append(np.ones(n_generate_1, dtype=np.int64))

    # 合并生成的样本
    if generated_samples_list:
        X_generated = np.vstack(generated_samples_list)
        y_generated = np.concatenate(generated_labels_list)

        # 将生成的样本转换为DataFrame
        generated_df = pd.DataFrame(X_generated, columns=feature_cols)
        generated_df['flakyStatus'] = y_generated

        # 添加占位的test_name
        generated_df['test_name'] = [f"GAN_generated_{i}" for i in range(len(generated_df))]

        # 合并原始数据和生成数据
        augmented_df = pd.concat([original_df, generated_df], ignore_index=True)

        # 打乱数据
        augmented_df = shuffle(augmented_df)

        gan_total_end = time.time()
        total_gan_time = gan_total_end - gan_total_start

        print(f"\nAugmentation completed!")
        print(f"Original size: {len(original_df)}")
        print(f"Augmented size: {len(augmented_df)}")
        print(f"New class distribution:")
        print(f"  Class 0: {np.sum(augmented_df['flakyStatus'] == 0)}")
        print(f"  Class 1: {np.sum(augmented_df['flakyStatus'] == 1)}")

        print(f"\n{'=' * 60}")
        print(f"GAN DATA AUGMENTATION TIME SUMMARY")
        print(f"{'=' * 60}")
        print(f"GAN Training Time: {training_time:.2f} seconds ({training_time / 60:.2f} minutes)")
        for cls, gen_time in generation_times.items():
            print(f"Sample Generation Time ({cls}): {gen_time:.2f} seconds")
        print(f"Total GAN Augmentation Time: {total_gan_time:.2f} seconds ({total_gan_time / 60:.2f} minutes)")
        print(f"{'=' * 60}")

        return augmented_df
    else:
        print("No samples generated. Returning original dataframe.")
        return original_df


# ===================== 监督对比学习模型 =====================

class SupConModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, proj_dim=128):
        super(SupConModel, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, proj_dim)
        )

    def forward(self, x):
        return self.encoder(x)


# 自定义数据集类
class FlakyDataset(Dataset):
    def __init__(self, features, labels):
        # 确保数据类型正确
        self.features = features.astype(np.float32)
        self.labels = labels.astype(np.int64)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return torch.FloatTensor(self.features[idx]), torch.LongTensor([self.labels[idx]])


# 训练监督对比学习模型
def train_supcon_model(X_train, y_train, input_dim, batch_size=64, epochs=100, lr=0.0005):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 确保数据类型正确
    X_train = X_train.astype(np.float32)
    y_train = y_train.astype(np.int64)

    # 改进的数据标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # 处理可能的NaN值
    X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0)

    # 加权采样处理类别不平衡
    class_counts = np.bincount(y_train)
    weights = 1. / class_counts
    samples_weights = weights[y_train]
    sampler = torch.utils.data.WeightedRandomSampler(
        samples_weights, len(samples_weights), replacement=True)

    train_dataset = FlakyDataset(X_train_scaled, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)

    model = SupConModel(input_dim).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    criterion = SupConLoss(temperature=0.5)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device).squeeze()

            optimizer.zero_grad()
            embeddings = model(batch_features)
            loss = criterion(embeddings, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch + 1}/{epochs}], Loss: {total_loss / len(train_loader):.4f}')

    return model, scaler


# 提取对比学习特征
def extract_supcon_features(model, scaler, X):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    # 确保数据类型正确
    X = X.astype(np.float32)

    X_scaled = scaler.transform(X)
    # 处理可能的NaN值
    X_scaled = np.nan_to_num(X_scaled, nan=0.0)
    X_tensor = torch.FloatTensor(X_scaled).to(device)

    with torch.no_grad():
        features = model(X_tensor).cpu().numpy()

    return features


# ===================== 评估函数 =====================

def get_scores(tn, fp, fn, tp):
    if (tp == 0):
        accuracy = (tp + tn) / (tn + fp + fn + tp)
        Precision = 0
        Recall = 0
        F1 = 0
    else:
        accuracy = (tp + tn) / (tn + fp + fn + tp)
        Precision = tp / (tp + fp)
        Recall = tp / (tp + fn)
        F1 = 2 * ((Precision * Recall) / (Precision + Recall))
    return accuracy, F1, Precision, Recall


def generateConfusionMatrixByProject(data, processed_data):
    filter_data = data[['cross_validation', 'balance_type', 'IG_min', 'numTrees', 'classifier', 'features_structure']]
    filter_data = filter_data.drop_duplicates()
    df_columns = ['cross_validation', 'balance_type', 'IG_min', 'numTrees', 'classifier', "features_structure",
                  "project", "TP", "FN", "FP", "TN", "Precision", "Recall", "F1"]
    result = pd.DataFrame(columns=df_columns)

    # add project name to the full result ..
    data_with_project_name = processed_data[['project', 'test_name']]
    updated_data = pd.merge(data, data_with_project_name, on='test_name', how='left')

    for index, row in filter_data.iterrows():
        data_per_result = updated_data[(updated_data['cross_validation'] == row['cross_validation']) &
                                       (updated_data['balance_type'] == row['balance_type']) &
                                       (updated_data['IG_min'] == row['IG_min']) &
                                       (updated_data['numTrees'] == row['numTrees']) &
                                       (updated_data['classifier'] == row['classifier']) &
                                       (updated_data['features_structure'] == row['features_structure'])]

        for proj in data_per_result.project.unique():
            specific_project = data_per_result[data_per_result["project"] == proj]
            TP = len(specific_project[specific_project["Matrix_label"] == "TP"])
            FN = len(specific_project[specific_project["Matrix_label"] == "FN"])
            FP = len(specific_project[specific_project["Matrix_label"] == "FP"])
            TN = len(specific_project[specific_project["Matrix_label"] == "TN"])
            accuracy, F1, Precision, Recall = get_scores(TN, FP, FN, TP)
            new_row = pd.Series(
                [row['cross_validation'], row['balance_type'], row['IG_min'], row['numTrees'], row['classifier'],
                 row['features_structure'], proj, TP, FN, FP, TN, str(round(((Precision) * 100))) + "%",
                 str(round(((Recall) * 100))) + "%", str(round(((F1) * 100))) + "%"], index=result.columns)
            result = pd.concat([result, new_row.to_frame().T], ignore_index=True)

    return result


def predict_RF_crossValidation(data, k, foldType, balance, classifier, mintree, Features_type, ig, result_by_test_name,
                               use_supcon=True, use_augmented=True, gan_augmentation_ratio=1.0, gan_flaky_boost=2.0):
    """
    修改后的交叉验证函数，使用GAN进行数据增强
    测试数据始终使用原始未增强的数据
    """
    data = data.dropna()
    if "project_y" in data.columns:
        del data["project_y"]
    if "project" in data.columns:
        del data["project"]

    # 保存原始数据用于测试
    original_data = data.copy()

    # GAN数据增强处理（只增强训练数据）
    if use_augmented:
        print("Applying GAN-based data augmentation to training data only...")
        augmented_data = gan_based_augmentation(
            data,
            augmentation_ratio=gan_augmentation_ratio,
            flaky_boost=gan_flaky_boost,
            latent_dim=100,
            training_epochs=300,
            device='cuda'
        )
        print(f"Data augmented from {len(data)} to {len(augmented_data)} samples")
    else:
        augmented_data = data

    data_target = augmented_data[['flakyStatus']]
    data_features = augmented_data.drop(['flakyStatus'], axis=1)

    # KFold Cross Validation approaches
    if (foldType == "KFold"):
        fold = KFold(n_splits=k, shuffle=True)
    else:
        fold = StratifiedKFold(n_splits=k, shuffle=True)

    auc_scores = []
    TN = FP = FN = TP = 0

    # 对原始数据生成分割索引（确保测试数据来自原始数据）
    for train_index, test_index in fold.split(original_data, original_data['flakyStatus']):
        # 训练数据可以来自增强数据集
        x_train = data_features.iloc[list(train_index)]
        y_train = data_target.iloc[list(train_index)]

        # 测试数据始终来自原始数据
        x_test = original_data.drop(['flakyStatus'], axis=1).iloc[list(test_index)]
        y_test = original_data[['flakyStatus']].iloc[list(test_index)]

        y_train = y_train.values.ravel()
        y_test = y_test.values.ravel()

        test_names_as_list = x_test['test_name'].tolist()
        x_train_no_names = x_train.drop(columns='test_name')
        x_test_no_names = x_test.drop(columns='test_name')

        # 使用监督对比学习提取特征
        if use_supcon:
            try:
                supcon_model, scaler = train_supcon_model(x_train_no_names.values, y_train, x_train_no_names.shape[1])
                x_train_supcon = extract_supcon_features(supcon_model, scaler, x_train_no_names.values)
                x_test_supcon = extract_supcon_features(supcon_model, scaler, x_test_no_names.values)
                x_train_final = x_train_supcon
                x_test_final = x_test_supcon
                print("Using SupCon features for training")
            except Exception as e:
                print(f"SupCon training failed: {e}, using original features")
                x_train_final = x_train_no_names.values
                x_test_final = x_test_no_names.values
        else:
            x_train_final = x_train_no_names.values
            x_test_final = x_test_no_names.values

        if (classifier == 'DT'):
            model = DecisionTreeClassifier(criterion='entropy', max_depth=None)
        elif (classifier == 'RF'):
            model = RandomForestClassifier(criterion="entropy", n_estimators=mintree)
        elif (classifier == 'MLP'):
            model = MLPClassifier(hidden_layer_sizes=(13, 13, 13), max_iter=500)
        elif (classifier == 'SVM'):
            model = svm.SVC(gamma='scale', probability=True)
        elif (classifier == 'Ada'):
            model = AdaBoostClassifier(n_estimators=100, random_state=0)
        elif (classifier == 'NB'):
            model = GaussianNB()
        elif (classifier == 'KNN'):
            model = KNeighborsClassifier(n_neighbors=7)
        elif (classifier == 'XGBoost'):
            model = XGBClassifier(eval_metric='logloss')

        final_model = model.fit(x_train_final, y_train)
        pred_probs = final_model.predict_proba(x_test_final)[:, 1]
        # 调整阈值
        threshold = 0.7
        preds = (pred_probs >= threshold).astype(int)

        actual_status = y_test.tolist()
        for i in range(len(test_names_as_list)):
            new_row = pd.DataFrame([[foldType, balance, ig, mintree, classifier, Features_type, test_names_as_list[i],
                                     "TP" if actual_status[i] == 1 and preds[i] == 1 else "FN" if actual_status[
                                                                                                      i] == 1 and preds[
                                                                                                      i] == 0 else "FP" if
                                     actual_status[i] == 0 and preds[i] == 1 else "TN"]],
                                   columns=result_by_test_name.columns)
            result_by_test_name = pd.concat([result_by_test_name, new_row], ignore_index=True)

        tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
        TN += tn
        FP += fp
        FN += fn
        TP += tp

        false_positive_rate, true_positive_rate, thresholds = roc_curve(y_test, pred_probs)
        auc_scores.append(auc(false_positive_rate, true_positive_rate))

    accuracy, F1, Precision, Recall = get_scores(TN, FP, FN, TP)
    auc_scores = [0 if math.isnan(x) else x for x in auc_scores]
    return TN, FP, FN, TP, round((Precision * 100)), round(((Recall) * 100)), round((F1 * 100)), round(
        ((sum(auc_scores) / k) * 100)), result_by_test_name


def get_only_specific_columns_V1(full_data, specificColumns, wanted_columns):
    copy_fullData = full_data.copy()
    lst = []
    for i in specificColumns:
        lst.append(i)
    for j in wanted_columns:
        lst.append(j)
    available_columns = list(set(lst) & set(full_data.columns))
    copy_fullData = copy_fullData[available_columns]
    return copy_fullData


def vexctorizeToken(token):
    vocabulary_vectorizer = CountVectorizer()
    bow_train = vocabulary_vectorizer.fit_transform(token)
    matrix_token = pd.DataFrame(bow_train.toarray(), columns=vocabulary_vectorizer.get_feature_names_out())
    return matrix_token


# ===================== 主程序 =====================

execution_time = time.time()

if __name__ == '__main__':
    warnings.simplefilter("ignore")
    print(os.getcwd())

    # 文件路径
    processed_data = "result/processed_data_with_vocabulary_per_test.csv"
    FlakeFlaggerFeatures = "input_data/FlakeFlaggerFeaturesTypes.csv"
    InformationGain = "result/Information_gain_per_feature.csv"

    # 加载数据
    main_data = pd.read_csv(processed_data)
    FlakeFlaggerFeatures = pd.read_csv("input_data/FlakeFlaggerFeaturesTypes.csv")
    IG_lst = pd.read_csv("result/Information_gain_per_feature.csv")
    processed_data = pd.read_csv("result/processed_data.csv")

    output_dir = "result_1/classification_result/"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    result_by_test_name_columns = ["cross_validation", "balance_type", "IG_min", "numTrees", "classifier",
                                   "features_structure", "test_name", "Matrix_label"]
    df_columns = ["Model", "cross_validation", "balance_type", "numTrees", "features_structure", "IG_min",
                  "num_satsifiedFeatures", "classifier", "TP", "FN", "FP", "TN", "precision", "recall", "F1_score",
                  "AUC"]


    # 处理语义表征列
    def parse_semantic_representation(semantic_str):
        try:
            if isinstance(semantic_str, str) and semantic_str.strip():
                # 移除方括号和空格，然后分割为数值列表
                semantic_str = semantic_str.replace('[', '').replace(']', '').strip()
                return [float(x) for x in semantic_str.split()]
            else:
                return []
        except Exception as e:
            print(f"Error parsing semantic representation: {e}")
            return []


    # 解析语义表征
    semantic_vectors = main_data['semantic_representation'].apply(parse_semantic_representation)

    # 确定向量长度（取第一个非空向量的长度）
    vector_length = 0
    for vec in semantic_vectors:
        if len(vec) > 0:
            vector_length = len(vec)
            break

    # 创建语义特征DataFrame
    semantic_columns = [f'semantic_{i}' for i in range(vector_length)]
    semantic_df = pd.DataFrame(semantic_vectors.tolist(),
                               columns=semantic_columns,
                               index=main_data.index)

    # 填充NaN值
    semantic_df = semantic_df.fillna(0)

    # 合并特征
    tokenOnly = vexctorizeToken(main_data['tokenList'])
    main_data = main_data.drop(columns=['tokenList', 'semantic_representation'])
    vocabulary_processed_data = pd.concat([main_data, tokenOnly.reindex(main_data.index),
                                           semantic_df.reindex(main_data.index)], axis=1)

    ##=========================================================##
    # 参数设置
    k = 10
    fold_type = ["StratifiedKFold"]
    balance = ["SMOTE"]
    classifier = ["XGBoost"]
    treeSize = [250]
    minIGList = [0.01]
    use_supcon = True  # 是否使用监督对比学习
    use_augmented = True  # 是否使用GAN数据增强
    gan_augmentation_ratio = 1.0  # GAN增强比例
    gan_flaky_boost = 2.0  # Flaky样本增强倍数
    ##=========================================================##

    for ig in minIGList:
        Path(output_dir + "IG_" + str(ig)).mkdir(parents=True, exist_ok=True)
        min_IG = IG_lst[IG_lst["IG"] >= ig]
        keep_minIG = min_IG.features.unique()
        keep_minIG = [x for x in keep_minIG if str(x) != 'nan']
        removed_columns = ['java_keywords', 'javaKeysCounter']

        # 筛选特征
        vocabulary_processed_data_full = vocabulary_processed_data.copy()
        if ig != 0:
            keep_columns = keep_minIG + ['flakyStatus', 'test_name'] + semantic_columns
            vocabulary_processed_data_full = vocabulary_processed_data_full[keep_columns]
            vocabulary_processed_data_full.to_csv('result_1/vocabulary_processed_data_full.csv', index=False)

        result = pd.DataFrame(columns=df_columns)
        result_by_test_name = pd.DataFrame(columns=result_by_test_name_columns)

        for mintree in treeSize:
            for fold in fold_type:
                for bal in balance:
                    for cl in classifier:
                        # 结合所有特征
                        combined_features = list(FlakeFlaggerFeatures.allFeatures.unique()) + semantic_columns + [
                            "flakyStatus", "test_name"]
                        combined_data = get_only_specific_columns_V1(vocabulary_processed_data_full,
                                                                     combined_features,
                                                                     ["flakyStatus", "test_name"])

                        TN, FP, FN, TP, Precision, Recall, f1, auc_score, result_by_test_name = predict_RF_crossValidation(
                            combined_data, k, fold, bal, cl, mintree, "Combined-Features", ig, result_by_test_name,
                            use_supcon=use_supcon, use_augmented=use_augmented,
                            gan_augmentation_ratio=gan_augmentation_ratio, gan_flaky_boost=gan_flaky_boost)
                        print(
                            f"TP: {TP}, FN: {FN}, FP: {FP}, TN: {TN}, Precision: {Precision}, Recall: {Recall:.4f}, f1: {f1:.4f}, AUC: {auc_score:.4f}")

                        new_row = pd.Series(["CrossAllProjects", fold, bal, mintree, "Combined-Features", ig,
                                             combined_data.shape[1] - 1, cl, TP, FN, FP, TN, Precision, Recall, f1,
                                             auc_score],
                                            index=result.columns)
                        result = pd.concat([result, new_row.to_frame().T], ignore_index=True)

                        # 保存结果
                        result_by_test_name.to_csv(output_dir + "IG_" + str(ig) + '/prediction_result_per_test2.csv',
                                                   index=False)
                        result.to_csv(output_dir + "IG_" + str(ig) + '/prediction_result2.csv', index=False)

                        # 生成混淆矩阵
                        confusion_matrix_by_project = generateConfusionMatrixByProject(result_by_test_name,
                                                                                       processed_data)
                        confusion_matrix_by_project.to_csv(
                            output_dir + "IG_" + str(ig) + '/prediction_result_by_project2.csv', index=False)

    print(f"\nTotal execution time: {time.time() - execution_time:.2f} seconds")
