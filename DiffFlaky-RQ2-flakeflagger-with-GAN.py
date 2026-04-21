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

# 导入PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


# 设置随机种子以确保可重复性
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(42)


# ==================== WGAN-GP 网络定义 ====================
class Generator(nn.Module):
    """生成器网络 - 生成少数类样本"""

    def __init__(self, latent_dim, output_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),

            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),

            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),

            nn.Linear(512, output_dim),
            nn.Tanh()  # 输出范围[-1, 1]
        )

    def forward(self, z):
        return self.model(z)


class Discriminator(nn.Module):
    """判别器/评论家网络"""

    def __init__(self, input_dim):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(128, 1)  # 输出一个标量分数
        )

    def forward(self, x):
        return self.model(x)


class WGAN_GP_Oversampler:
    """
    WGAN-GP (Wasserstein GAN with Gradient Penalty) 过采样器
    专门为表格型不平衡数据设计
    """

    def __init__(self, latent_dim=100, n_critic=5, lambda_gp=10,
                 n_epochs=100, batch_size=32, learning_rate=0.0001,
                 verbose=True, device=None):
        """
        参数:
        -----------
        latent_dim : int, 默认=100
            潜在空间的维度
        n_critic : int, 默认=5
            每训练一次生成器，训练判别器的次数
        lambda_gp : float, 默认=10
            梯度惩罚系数
        n_epochs : int, 默认=100
            训练轮数
        batch_size : int, 默认=32
            批大小
        learning_rate : float, 默认=0.0001
            学习率
        verbose : bool, 默认=True
            是否打印训练进度
        device : str, 默认=None
            使用的设备('cuda' 或 'cpu')，None则自动选择
        """
        self.latent_dim = latent_dim
        self.n_critic = n_critic
        self.lambda_gp = lambda_gp
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.verbose = verbose
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if self.verbose:
            print(f"使用设备: {self.device}")

    def _compute_gradient_penalty(self, discriminator, real_samples, fake_samples):
        """计算WGAN-GP的梯度惩罚项"""
        batch_size = real_samples.size(0)

        # 生成随机插值系数
        alpha = torch.rand(batch_size, 1).to(self.device)
        alpha = alpha.expand_as(real_samples)

        # 在真实样本和假样本之间进行插值
        interpolated = (alpha * real_samples + (1 - alpha) * fake_samples).requires_grad_(True)

        # 计算判别器对插值样本的输出
        d_interpolated = discriminator(interpolated)

        # 计算梯度
        gradients = torch.autograd.grad(
            outputs=d_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(d_interpolated),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]

        # 计算梯度惩罚
        gradients = gradients.view(batch_size, -1)
        gradient_norm = gradients.norm(2, dim=1)
        gradient_penalty = ((gradient_norm - 1) ** 2).mean() * self.lambda_gp

        return gradient_penalty

    def _normalize_data(self, X):
        """标准化数据到[-1, 1]范围"""
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # 使用tanh的输出范围[-1, 1]，但为了稳定性，将数据缩放到[-0.9, 0.9]
        X_normalized = np.clip(X_scaled, -3, 3) / 3  # 将大部分数据映射到[-1, 1]

        return X_normalized

    def _denormalize_data(self, X_normalized):
        """将标准化后的数据还原"""
        # 从[-1, 1]范围恢复到标准化后的范围
        X_scaled = X_normalized * 3
        # 逆标准化
        X_original = self.scaler.inverse_transform(X_scaled)
        return X_original

    def fit_resample(self, X, y):
        """
        拟合GAN并生成平衡后的样本

        参数:
        -----------
        X : array-like, shape (n_samples, n_features)
            特征矩阵
        y : array-like, shape (n_samples,)
            标签

        返回:
        --------
        X_resampled : array-like, shape (balanced_samples, n_features)
            平衡后的特征矩阵
        y_resampled : array-like, shape (balanced_samples,)
            平衡后的标签
        """
        # 转换为numpy数组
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

        # 如果少数类样本太少，GAN可能无法有效训练
        if n_minority < 10:
            if self.verbose:
                print(f"警告: 少数类样本过少({n_minority})，使用RandomOverSampler代替")
            from imblearn.over_sampling import RandomOverSampler
            ros = RandomOverSampler(random_state=42)
            return ros.fit_resample(X, y)

        if self.verbose:
            print(f"需要生成 {n_to_generate} 个少数类样本")

        # 标准化数据
        X_minority_normalized = self._normalize_data(X_minority)

        # 转换为PyTorch张量
        data_tensor = torch.FloatTensor(X_minority_normalized).to(self.device)
        dataset = TensorDataset(data_tensor)

        # 调整批大小
        actual_batch_size = min(self.batch_size, len(X_minority_normalized))
        dataloader = DataLoader(dataset, batch_size=actual_batch_size, shuffle=True)

        # 初始化网络
        input_dim = X.shape[1]
        generator = Generator(self.latent_dim, input_dim).to(self.device)
        discriminator = Discriminator(input_dim).to(self.device)

        # 优化器（使用Adam优化器，betas参数如论文推荐）
        g_optimizer = optim.Adam(generator.parameters(), lr=self.learning_rate, betas=(0.5, 0.9))
        d_optimizer = optim.Adam(discriminator.parameters(), lr=self.learning_rate, betas=(0.5, 0.9))

        # 训练GAN
        if self.verbose:
            print("开始训练WGAN-GP...")

        for epoch in range(self.n_epochs):
            epoch_d_losses = []
            epoch_g_losses = []

            for batch_idx, (real_data,) in enumerate(dataloader):
                current_batch_size = real_data.size(0)

                # 训练判别器
                for _ in range(self.n_critic):
                    # 生成假样本
                    z = torch.randn(current_batch_size, self.latent_dim).to(self.device)
                    fake_data = generator(z)

                    # 计算判别器损失
                    d_real = discriminator(real_data)
                    d_fake = discriminator(fake_data)

                    # 计算梯度惩罚
                    gp = self._compute_gradient_penalty(discriminator, real_data, fake_data)

                    # WGAN损失
                    d_loss = -torch.mean(d_real) + torch.mean(d_fake) + gp

                    d_optimizer.zero_grad()
                    d_loss.backward()
                    d_optimizer.step()

                    epoch_d_losses.append(d_loss.item())

                # 训练生成器
                z = torch.randn(current_batch_size, self.latent_dim).to(self.device)
                fake_data = generator(z)
                g_loss = -torch.mean(discriminator(fake_data))

                g_optimizer.zero_grad()
                g_loss.backward()
                g_optimizer.step()

                epoch_g_losses.append(g_loss.item())

            # 打印进度
            if self.verbose and (epoch + 1) % max(1, self.n_epochs // 5) == 0:
                avg_d_loss = np.mean(epoch_d_losses)
                avg_g_loss = np.mean(epoch_g_losses)
                print(f"  Epoch [{epoch + 1}/{self.n_epochs}], D_loss: {avg_d_loss:.4f}, G_loss: {avg_g_loss:.4f}")

        if self.verbose:
            print("GAN训练完成，开始生成合成样本...")

        # 生成合成样本
        generator.eval()
        synthetic_samples = []

        with torch.no_grad():
            n_batches = (n_to_generate + self.batch_size - 1) // self.batch_size
            for _ in range(n_batches):
                z = torch.randn(self.batch_size, self.latent_dim).to(self.device)
                fake = generator(z)
                synthetic_samples.extend(fake.cpu().numpy())

        # 截取需要的数量
        synthetic_samples = np.array(synthetic_samples[:n_to_generate])

        # 添加小噪声使样本更多样化，但保持合理性
        noise_scale = 0.05 * np.std(X_minority_normalized, axis=0)
        noise = np.random.normal(0, noise_scale, synthetic_samples.shape)
        synthetic_samples = synthetic_samples + noise

        # 确保值在[-1, 1]范围内
        synthetic_samples = np.clip(synthetic_samples, -1, 1)

        # 逆标准化
        synthetic_samples_original = self._denormalize_data(synthetic_samples)

        # 确保生成的样本特征合理（处理离散特征等）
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


def predict_RF_crossValidation(data, k, foldType, balance, classifier, mintree, Features_type, ig, result_by_test_name):
    data = data.dropna()
    if "project_y" in data.columns:
        del data["project_y"]
    if "project" in data.columns:
        del data["project"]
    data_target = data[['flakyStatus']]
    data = data.drop(['flakyStatus'], axis=1)

    # KFold Cross Validation approaches
    if (foldType == "KFold"):
        fold = KFold(n_splits=k, shuffle=True, random_state=42)
    else:
        fold = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)

    auc_scores = []
    TN = FP = FN = TP = 0

    # 记录GAN总用时
    total_gan_time = 0

    for fold_idx, (train_index, test_index) in enumerate(fold.split(data, data_target)):
        if balance == "GAN" or balance == "WGAN-GP":
            print(f"  处理第 {fold_idx + 1}/{k} 折，使用WGAN-GP过采样...")

        x_train, x_test = data.iloc[list(train_index)], data.iloc[list(test_index)]
        y_train, y_test = data_target.iloc[list(train_index)], data_target.iloc[list(test_index)]

        # Ensure y_train and y_test are 1D arrays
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
        elif (balance == "GAN" or balance == "WGAN-GP"):
            # 开始计时
            fold_start_time = time.time()

            # 使用WGAN-GP过采样
            try:
                wgan_oversampler = WGAN_GP_Oversampler(
                    latent_dim=min(50, x_train.shape[1] * 2),  # 潜在维度不超过特征数的2倍
                    n_critic=5,
                    lambda_gp=10,
                    n_epochs=80,  # 训练轮数
                    batch_size=min(32, len(x_train)),
                    learning_rate=0.0001,
                    verbose=False  # 避免在交叉验证中打印过多信息
                )
                x_train_array, y_train = wgan_oversampler.fit_resample(x_train.values, y_train)
                x_train = pd.DataFrame(x_train_array, columns=x_train.columns)

                # 计算本折用时
                fold_time = time.time() - fold_start_time
                total_gan_time += fold_time
                print(f"    第 {fold_idx + 1} 折 WGAN-GP 训练用时: {fold_time:.2f} 秒")
                print(f"    累计用时: {total_gan_time:.2f} 秒")

            except Exception as e:
                print(f"    WGAN-GP训练失败: {e}，回退到RandomOverSampler")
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

        # auc computation
        if hasattr(final_model, "predict_proba"):
            y_pred_proba = final_model.predict_proba(x_test)[:, 1]
            false_positive_rate, true_positive_rate, thresholds = roc_curve(y_test, y_pred_proba)
        else:
            false_positive_rate, true_positive_rate, thresholds = roc_curve(y_test, preds)
        auc_scores.append(auc(false_positive_rate, true_positive_rate))

    # 输出GAN总用时统计
    if (balance == "GAN" or balance == "WGAN-GP"):
        print(f"\n{'=' * 50}")
        print(f"WGAN-GP 数据增强总用时: {total_gan_time:.2f} 秒")
        print(f"平均每折用时: {total_gan_time / k:.2f} 秒")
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
    print("开始执行WGAN-GP过采样分类实验")
    print(f"PyTorch版本: {torch.__version__}")
    print(f"设备: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 80)

    # 读取数据
    processed_data = "result/processed_data_with_vocabulary_per_test.csv"
    FlakeFlaggerFeatures = "input_data/FlakeFlaggerFeaturesTypes.csv"
    InformationGain = "result/Information_gain_per_feature.csv"

    # vocabulary data _ processed data
    main_data = pd.read_csv(processed_data)
    FlakeFlaggerFeatures = pd.read_csv("input_data/FlakeFlaggerFeaturesTypes.csv")
    IG_lst = pd.read_csv("result/Information_gain_per_feature.csv")
    processed_data = pd.read_csv("result/processed_data.csv")

    output_dir = "result/classification_result_GAN/"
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
    balance = ["GAN"]
    classifier = ["RF"]
    treeSize = [250]
    minIGList = [0.01]
    ##=========================================================##

    for ig in minIGList:
        print(f"\n{'=' * 80}")
        print(f"开始处理 IG_min = {ig}")
        print(f"{'=' * 80}")

        # 创建IG子文件夹
        Path(output_dir + "IG_" + str(ig)).mkdir(parents=True, exist_ok=True)
        min_IG = IG_lst[IG_lst["IG"] >= ig]
        keep_minIG = min_IG.features.unique()
        keep_minIG = [x for x in keep_minIG if str(x) != 'nan']

        # 数据筛选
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

                        # 获取FlakeFlagger特征
                        only_processed_data = get_only_specific_columns_V1(vocabulary_processed_data_full,
                                                                           FlakeFlaggerFeatures.allFeatures.unique(),
                                                                           ["flakyStatus", "test_name"])

                        print(f"特征数量: {only_processed_data.shape[1] - 1}")
                        print(f"样本数量: {only_processed_data.shape[0]}")

                        # 检查类别不平衡情况
                        flaky_counts = only_processed_data['flakyStatus'].value_counts()
                        print(f"类别分布: 非flaky={flaky_counts[0]}, flaky={flaky_counts[1]}")

                        # 执行交叉验证
                        start_time = time.time()
                        TN, FP, FN, TP, Precision, Recall, f1, auc_score, result_by_test_name = predict_RF_crossValidation(
                            only_processed_data, k, fold, bal, cl, mintree, "Flake-Flagger-Features", ig,
                            result_by_test_name)
                        elapsed_time = time.time() - start_time

                        # 保存结果
                        new_row = pd.Series(["CrossAllProjects", fold, bal, mintree, "Flake-Flagger-Features", ig,
                                             only_processed_data.shape[1] - 1, cl, TP, FN, FP, TN, Precision, Recall,
                                             f1, auc_score],
                                            index=result.columns)
                        result = pd.concat([result, new_row.to_frame().T], ignore_index=True)

                        print(f"\n结果汇总:")
                        print(f"  TP: {TP}, FN: {FN}, FP: {FP}, TN: {TN}")
                        print(f"  Precision: {Precision}%, Recall: {Recall}%, F1: {f1}%, AUC: {auc_score}%")
                        print(f"  耗时: {elapsed_time:.2f} 秒")

                        # 保存结果文件
                        result_by_test_name.to_csv(output_dir + "IG_" + str(ig) + '/prediction_result_per_test.csv',
                                                   index=False)
                        result.to_csv(output_dir + "IG_" + str(ig) + '/prediction_result.csv', index=False)

                        # 生成按项目的混淆矩阵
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
