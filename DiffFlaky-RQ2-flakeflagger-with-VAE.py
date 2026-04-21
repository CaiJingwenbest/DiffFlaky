import io
import time
import warnings
import numpy as np
import os
import sys
from pathlib import Path
import ast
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
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(42)


class VAE(nn.Module):

    def __init__(self, input_dim, hidden_dim=256, latent_dim=32):
        super(VAE, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # 编码器
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
        )

        # 均值和方差层
        self.fc_mu = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, latent_dim)

        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),

            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),

            nn.Linear(hidden_dim, input_dim),
            nn.Tanh()  # 输出范围[-1, 1]
        )

    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar

    def generate(self, n_samples, device='cpu'):
        self.eval()
        with torch.no_grad():
            z = torch.randn(n_samples, self.latent_dim).to(device)
            generated = self.decode(z)
        return generated


class VAE_Oversampler:
    def __init__(self, hidden_dim=256, latent_dim=32, n_epochs=100,
                 batch_size=32, learning_rate=0.001, beta=1.0,
                 verbose=True, device=None):

        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.beta = beta
        self.verbose = verbose
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if self.verbose:
            print(f"VAE过采样器使用设备: {self.device}")

    def _loss_function(self, recon_x, x, mu, logvar):
        recon_loss = F.mse_loss(recon_x, x, reduction='sum')

        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

        total_loss = recon_loss + self.beta * kl_loss

        return total_loss, recon_loss, kl_loss

    def _normalize_data(self, X):
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        X_normalized = np.clip(X_scaled, -3, 3) / 3

        return X_normalized

    def _denormalize_data(self, X_normalized):
        X_scaled = X_normalized * 3
        X_original = self.scaler.inverse_transform(X_scaled)
        return X_original

    def fit_resample(self, X, y):
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values

        # 分离少数类和多数类
        X_minority = X[y == 1]
        X_majority = X[y == 0]

        n_minority = len(X_minority)
        n_majority = len(X_majority)

        if self.verbose:
            print(f"原始数据统计: 多数类={n_majority}, 少数类={n_minority}, 不平衡比={n_majority / n_minority:.2f}")

        # 如果少数类已经足够多，不需要生成
        if n_minority >= n_majority:
            if self.verbose:
                print("少数类样本数不少于多数类，无需生成")
            return X, y

        # 需要生成的样本数量
        n_to_generate = n_majority - n_minority

        # 如果少数类样本太少，使用简单的过采样
        if n_minority < 5:
            if self.verbose:
                print(f"警告: 少数类样本过少({n_minority})，使用RandomOverSampler代替")
            from imblearn.over_sampling import RandomOverSampler
            ros = RandomOverSampler(random_state=42)
            return ros.fit_resample(X, y)

        if self.verbose:
            print(f"需要生成 {n_to_generate} 个少数类样本")
            print(f"VAE结构: 输入维度={X.shape[1]}, 隐藏层={self.hidden_dim}, 潜在维度={self.latent_dim}")

        # 标准化数据
        X_minority_normalized = self._normalize_data(X_minority)

        # 转换为PyTorch张量
        data_tensor = torch.FloatTensor(X_minority_normalized).to(self.device)
        dataset = TensorDataset(data_tensor)

        # 调整批大小
        actual_batch_size = min(self.batch_size, len(X_minority_normalized))
        dataloader = DataLoader(dataset, batch_size=actual_batch_size, shuffle=True)

        # 初始化VAE
        vae = VAE(
            input_dim=X.shape[1],
            hidden_dim=self.hidden_dim,
            latent_dim=self.latent_dim
        ).to(self.device)

        # 优化器
        optimizer = optim.Adam(vae.parameters(), lr=self.learning_rate)

        # 学习率调度器
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, verbose=self.verbose
        )

        # 训练VAE
        if self.verbose:
            print("开始训练VAE...")

        best_loss = float('inf')
        patience_counter = 0
        early_stop_patience = 20

        for epoch in range(self.n_epochs):
            epoch_total_loss = 0
            epoch_recon_loss = 0
            epoch_kl_loss = 0
            n_batches = 0

            vae.train()
            for batch_idx, (data,) in enumerate(dataloader):
                optimizer.zero_grad()

                # 前向传播
                recon_batch, mu, logvar = vae(data)

                # 计算损失
                loss, recon_loss, kl_loss = self._loss_function(recon_batch, data, mu, logvar)

                # 反向传播
                loss.backward()

                # 梯度裁剪，防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(vae.parameters(), max_norm=1.0)

                optimizer.step()

                epoch_total_loss += loss.item()
                epoch_recon_loss += recon_loss.item()
                epoch_kl_loss += kl_loss.item()
                n_batches += 1

            # 计算平均损失
            avg_total_loss = epoch_total_loss / n_batches
            avg_recon_loss = epoch_recon_loss / n_batches
            avg_kl_loss = epoch_kl_loss / n_batches

            # 更新学习率
            scheduler.step(avg_total_loss)

            # 早停
            if avg_total_loss < best_loss:
                best_loss = avg_total_loss
                patience_counter = 0
                # 保存最佳模型
                best_vae_state = vae.state_dict()
            else:
                patience_counter += 1

            # 打印进度
            if self.verbose and (epoch + 1) % max(1, self.n_epochs // 10) == 0:
                print(f"  Epoch [{epoch + 1}/{self.n_epochs}], "
                      f"Total Loss: {avg_total_loss:.4f}, "
                      f"Recon Loss: {avg_recon_loss:.4f}, "
                      f"KL Loss: {avg_kl_loss:.4f}, "
                      f"LR: {optimizer.param_groups[0]['lr']:.6f}")

            # 早停
            if patience_counter >= early_stop_patience:
                if self.verbose:
                    print(f"  早停在 epoch {epoch + 1}")
                break

        # 加载最佳模型
        vae.load_state_dict(best_vae_state)

        if self.verbose:
            print("VAE训练完成，开始生成合成样本...")

        # 生成合成样本
        vae.eval()
        synthetic_samples = []

        # 生成多个批次
        with torch.no_grad():
            n_batches = (n_to_generate + self.batch_size - 1) // self.batch_size
            for _ in range(n_batches):
                generated = vae.generate(self.batch_size, self.device)
                synthetic_samples.extend(generated.cpu().numpy())

        # 截取需要的数量
        synthetic_samples = np.array(synthetic_samples[:n_to_generate])

        # 添加适量噪声使样本更多样化
        noise_scale = 0.03 * np.std(X_minority_normalized, axis=0)
        noise = np.random.normal(0, noise_scale, synthetic_samples.shape)
        synthetic_samples = synthetic_samples + noise

        # 确保值在[-1, 1]范围内
        synthetic_samples = np.clip(synthetic_samples, -1, 1)

        # 逆标准化
        synthetic_samples_original = self._denormalize_data(synthetic_samples)

        # 后处理：确保生成的样本特征合理
        for col_idx in range(synthetic_samples_original.shape[1]):
            # 对于整数特征（如计数），四舍五入到整数
            if col_idx < X.shape[1] and np.all(X[:, col_idx] == np.round(X[:, col_idx])):
                synthetic_samples_original[:, col_idx] = np.round(synthetic_samples_original[:, col_idx])

            # 对于二值特征（0/1），使用阈值
            unique_vals = np.unique(X[:, col_idx])
            if len(unique_vals) == 2 and set(unique_vals) == {0, 1}:
                synthetic_samples_original[:, col_idx] = (synthetic_samples_original[:, col_idx] > 0.5).astype(int)

        if self.verbose:
            print(f"成功生成 {len(synthetic_samples_original)} 个合成样本")

        # 合并原始多数类、原始少数类和生成的样本
        X_balanced = np.vstack([X_majority, X_minority, synthetic_samples_original])
        y_balanced = np.concatenate([np.zeros(n_majority), np.ones(n_minority + n_to_generate)])

        # 随机打乱
        shuffle_idx = np.random.permutation(len(X_balanced))
        X_balanced = X_balanced[shuffle_idx]
        y_balanced = y_balanced[shuffle_idx]

        if self.verbose:
            print(f"平衡后数据统计: 多数类={n_majority}, 少数类={n_minority + n_to_generate}")

        return X_balanced, y_balanced


# ==================== 原有的函数定义 ====================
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


def predict_RF_crossValidation(data, k, foldType, balance, classifier, mintree, Features_type, ig, result_by_test_name):
    data = data.dropna()
    if "project_y" in data.columns:
        del data["project_y"]
    if "project" in data.columns:
        del data["project"]
    data_target = data[['flakyStatus']]
    data = data.drop(['flakyStatus'], axis=1)

    if (foldType == "KFold"):
        fold = KFold(n_splits=k, shuffle=True, random_state=42)
    else:
        fold = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)

    auc_scores = []
    TN = FP = FN = TP = 0

    # 记录VAE总用时
    total_vae_time = 0

    for fold_idx, (train_index, test_index) in enumerate(fold.split(data, data_target)):
        if balance == "VAE" or balance == "BetaVAE":
            print(f"  处理第 {fold_idx + 1}/{k} 折，使用VAE过采样...")

        x_train, x_test = data.iloc[list(train_index)], data.iloc[list(test_index)]
        y_train, y_test = data_target.iloc[list(train_index)], data_target.iloc[list(test_index)]

        y_train = y_train.values.ravel()
        y_test = y_test.values.ravel()

        test_names_as_list = x_test['test_name'].tolist()
        x_train = x_train.drop(columns='test_name')
        x_test = x_test.drop(columns='test_name')

        # 采样策略
        if (balance == "SMOTE"):
            oversample = SMOTE(random_state=42)
            x_train, y_train = oversample.fit_resample(x_train, y_train)
        elif (balance == "undersampling"):
            undersampling = RandomUnderSampler(random_state=42)
            x_train, y_train = undersampling.fit_resample(x_train, y_train)
        elif (balance == "VAE"):
            # 开始计时
            vae_start_time = time.time()

            # 使用标准VAE过采样
            try:
                vae_oversampler = VAE_Oversampler(
                    hidden_dim=min(256, x_train.shape[1] * 4),
                    latent_dim=min(32, x_train.shape[1] // 2),
                    n_epochs=80,
                    batch_size=min(32, len(x_train)),
                    learning_rate=0.001,
                    beta=1.0,
                    verbose=False
                )
                x_train_array, y_train = vae_oversampler.fit_resample(x_train.values, y_train)
                x_train = pd.DataFrame(x_train_array, columns=x_train.columns)

                # 计算本折VAE用时
                vae_fold_time = time.time() - vae_start_time
                total_vae_time += vae_fold_time
                print(f"    第 {fold_idx + 1} 折 VAE 训练用时: {vae_fold_time:.2f} 秒")
                print(f"    VAE 累计用时: {total_vae_time:.2f} 秒")

            except Exception as e:
                print(f"    VAE训练失败: {e}，回退到RandomOverSampler")
                from imblearn.over_sampling import RandomOverSampler
                ros = RandomOverSampler(random_state=42)
                x_train, y_train = ros.fit_resample(x_train, y_train)

        elif (balance == "BetaVAE"):
            # 开始计时
            betavae_start_time = time.time()

            # 使用Beta-VAE过采样（学习更解耦的表示）
            try:
                betavae_oversampler = BetaVAE_Oversampler(
                    hidden_dim=min(256, x_train.shape[1] * 4),
                    latent_dim=min(32, x_train.shape[1] // 2),
                    n_epochs=80,
                    batch_size=min(32, len(x_train)),
                    learning_rate=0.001,
                    beta=4.0,  # Beta系数，越大表示越强调解耦
                    verbose=False
                )
                x_train_array, y_train = betavae_oversampler.fit_resample(x_train.values, y_train)
                x_train = pd.DataFrame(x_train_array, columns=x_train.columns)

                # 计算本折BetaVAE用时
                betavae_fold_time = time.time() - betavae_start_time
                total_vae_time += betavae_fold_time
                print(f"    第 {fold_idx + 1} 折 Beta-VAE 训练用时: {betavae_fold_time:.2f} 秒")
                print(f"    Beta-VAE 累计用时: {total_vae_time:.2f} 秒")

            except Exception as e:
                print(f"    Beta-VAE训练失败: {e}，回退到RandomOverSampler")
                from imblearn.over_sampling import RandomOverSampler
                ros = RandomOverSampler(random_state=42)
                x_train, y_train = ros.fit_resample(x_train, y_train)

        # 分类器
        if (classifier == 'DT'):
            model = DecisionTreeClassifier(criterion='entropy', max_depth=None, random_state=42)
        elif (classifier == 'RF'):
            model = RandomForestClassifier(criterion="entropy", n_estimators=mintree, random_state=42, n_jobs=-1)
        elif (classifier == 'MLP'):
            model = MLPClassifier(hidden_layer_sizes=(13, 13, 13), max_iter=50, random_state=42)
        elif (classifier == 'SVM'):
            model = svm.SVC(gamma='scale', random_state=42, probability=True)
        elif (classifier == 'Ada'):
            model = AdaBoostClassifier(n_estimators=100, random_state=42)
        elif (classifier == 'NB'):
            model = GaussianNB()
        elif (classifier == 'KNN'):
            model = KNeighborsClassifier(n_neighbors=7)

        final_model = model.fit(x_train, y_train)
        preds = final_model.predict(x_test)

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

        if hasattr(final_model, "predict_proba"):
            y_pred_proba = final_model.predict_proba(x_test)[:, 1]
            false_positive_rate, true_positive_rate, thresholds = roc_curve(y_test, y_pred_proba)
        else:
            false_positive_rate, true_positive_rate, thresholds = roc_curve(y_test, preds)
        auc_scores.append(auc(false_positive_rate, true_positive_rate))

    # 输出VAE总用时统计
    if (balance == "VAE" or balance == "BetaVAE"):
        print(f"\n{'=' * 50}")
        if balance == "VAE":
            print(f"VAE 数据增强总用时: {total_vae_time:.2f} 秒")
        else:
            print(f"Beta-VAE 数据增强总用时: {total_vae_time:.2f} 秒")
        print(f"平均每折用时: {total_vae_time / k:.2f} 秒")
        print(f"{'=' * 50}\n")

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


def vectorizeToken(token):
    vocabulary_vectorizer = CountVectorizer()
    bow_train = vocabulary_vectorizer.fit_transform(token)
    matrix_token = pd.DataFrame(bow_train.toarray(), columns=vocabulary_vectorizer.get_feature_names_out())
    return matrix_token


# ==================== 主程序 ====================
if __name__ == '__main__':
    execution_time = time.time()

    print("=" * 80)
    print("开始执行VAE过采样分类实验")
    print(f"PyTorch版本: {torch.__version__}")
    print(f"设备: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 80)

    # 读取数据
    processed_data = "result/processed_data_with_vocabulary_per_test.csv"
    FlakeFlaggerFeatures = "input_data/FlakeFlaggerFeaturesTypes.csv"
    InformationGain = "result/Information_gain_per_feature.csv"

    main_data = pd.read_csv(processed_data)
    FlakeFlaggerFeatures = pd.read_csv("input_data/FlakeFlaggerFeaturesTypes.csv")
    IG_lst = pd.read_csv("result/Information_gain_per_feature.csv")
    processed_data = pd.read_csv("result/processed_data.csv")

    output_dir = "result/classification_result_VAE/"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    result_by_test_name_columns = ["cross_validation", "balance_type", "IG_min", "numTrees", "classifier",
                                   "features_structure", "test_name", "Matrix_label"]
    df_columns = ["Model", "cross_validation", "balance_type", "numTrees", "features_structure", "IG_min",
                  "num_satsifiedFeatures", "classifier", "TP", "FN", "FP", "TN", "precision", "recall", "F1_score",
                  "AUC"]

    # 向量化token
    tokenOnly = vectorizeToken(main_data['tokenList'])
    main_data = main_data.drop(columns=['tokenList'])
    vocabulary_processed_data = pd.concat([main_data, tokenOnly.reindex(main_data.index)], axis=1)

    ##=========================================================##
    # 实验参数配置
    k = 10  # 交叉验证折数
    fold_type = ["StratifiedKFold"]
    balance = ["VAE"]
    classifier = ["RF"]
    treeSize = [250]
    minIGList = [0.01]
    ##=========================================================##

    for ig in minIGList:
        print(f"\n{'=' * 80}")
        print(f"开始处理 IG_min = {ig}")
        print(f"{'=' * 80}")

        Path(output_dir + "IG_" + str(ig)).mkdir(parents=True, exist_ok=True)
        min_IG = IG_lst[IG_lst["IG"] >= ig]
        keep_minIG = min_IG.features.unique()
        keep_minIG = [x for x in keep_minIG if str(x) != 'nan']

        vocabulary_processed_data_full = vocabulary_processed_data.copy()
        if (ig != 0):
            keep_columns = keep_minIG + ['flakyStatus', 'test_name']
            vocabulary_processed_data_full = vocabulary_processed_data_full[keep_columns]

        result = pd.DataFrame(columns=df_columns)
        result_by_test_name = pd.DataFrame(columns=result_by_test_name_columns)

        for mintree in treeSize:
            for fold in fold_type:
                for bal in balance:
                    for cl in classifier:
                        print(f"\n{'=' * 80}")
                        print(f"配置: IG_min={ig}, numTrees={mintree}, classifier={cl}, balance={bal}")
                        print(f"{'=' * 80}")

                        only_processed_data = get_only_specific_columns_V1(vocabulary_processed_data_full,
                                                                           FlakeFlaggerFeatures.allFeatures.unique(),
                                                                           ["flakyStatus", "test_name"])

                        print(f"特征数量: {only_processed_data.shape[1] - 1}")
                        print(f"样本数量: {only_processed_data.shape[0]}")

                        flaky_counts = only_processed_data['flakyStatus'].value_counts()
                        print(f"类别分布: 非flaky={flaky_counts[0]}, flaky={flaky_counts[1]}")

                        start_time = time.time()
                        TN, FP, FN, TP, Precision, Recall, f1, auc_score, result_by_test_name = predict_RF_crossValidation(
                            only_processed_data, k, fold, bal, cl, mintree, "Flake-Flagger-Features", ig,
                            result_by_test_name)
                        elapsed_time = time.time() - start_time

                        new_row = pd.Series(["CrossAllProjects", fold, bal, mintree, "Flake-Flagger-Features", ig,
                                             only_processed_data.shape[1] - 1, cl, TP, FN, FP, TN, Precision, Recall,
                                             f1, auc_score],
                                            index=result.columns)
                        result = pd.concat([result, new_row.to_frame().T], ignore_index=True)

                        print(f"\n结果汇总:")
                        print(f"  TP: {TP}, FN: {FN}, FP: {FP}, TN: {TN}")
                        print(f"  Precision: {Precision}%, Recall: {Recall}%, F1: {f1}%, AUC: {auc_score}%")
                        print(f"  耗时: {elapsed_time:.2f} 秒")

                        result_by_test_name.to_csv(output_dir + "IG_" + str(ig) + '/prediction_result_per_test.csv',
                                                   index=False)
                        result.to_csv(output_dir + "IG_" + str(ig) + '/prediction_result.csv', index=False)

                        confusion_matrix_by_project = generateConfusionMatrixByProject(result_by_test_name,
                                                                                       processed_data)
                        confusion_matrix_by_project.to_csv(
                            output_dir + "IG_" + str(ig) + '/prediction_result_by_project.csv',
                            index=False)

        print(f"\nIG_min={ig} 的实验完成!")

    total_time = time.time() - execution_time
    print(f"\n{'=' * 80}")
    print(f"所有实验完成! 总耗时: {total_time:.2f} 秒 ({total_time / 60:.2f} 分钟)")
    print(f"{'=' * 80}")
