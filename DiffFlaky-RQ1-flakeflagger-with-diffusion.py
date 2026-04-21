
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

# 导入深度学习相关库
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

# 忽略警告
warnings.simplefilter("ignore")


# ==================== 条件扩散模型类定义 ====================

class ConditionalDiffusionModel(nn.Module):
    """条件扩散模型 - 学习p(x|y)而不是p(x)"""

    def __init__(self, input_dim, condition_dim=1, hidden_dims=[256, 512, 256]):
        super().__init__()
        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.time_embed_dim = 128

        # 条件嵌入
        self.condition_embed = nn.Sequential(
            nn.Linear(condition_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128)
        )

        # 时间步嵌入
        self.time_embed = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )

        # 主网络：输入 = 噪声数据 + 条件 + 时间步
        encoder_layers = []
        prev_dim = input_dim + 128 + 128  # x + condition_emb + time_emb

        for hidden_dim in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(0.2))
            prev_dim = hidden_dim

        decoder_layers = []
        for hidden_dim in reversed(hidden_dims[:-1]):
            decoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.Dropout(0.2))
            prev_dim = hidden_dim

        decoder_layers.append(nn.Linear(prev_dim, input_dim))

        self.network = nn.Sequential(*encoder_layers, *decoder_layers)

    def forward(self, x, t, y):
        # 时间嵌入
        t_emb = self._time_embedding(t)
        t_emb = self.time_embed(t_emb)

        # 条件嵌入
        y_emb = self.condition_embed(y)

        # 拼接
        x_with_cond = torch.cat([x, y_emb, t_emb], dim=-1)

        return self.network(x_with_cond)

    def _time_embedding(self, t):
        """时间步正弦编码"""
        device = t.device
        half_dim = 64
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class ImprovedDiffusionAugmenter:
    """
    改进的扩散模型数据增强器
    支持条件生成和边界样本生成
    支持同时增强两类样本
    """

    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu', verbose=False):
        self.device = device
        self.model = None
        self.scaler = StandardScaler()
        self.n_steps = 500
        self.beta_schedule = self._get_beta_schedule()
        self.verbose = verbose
        self.quality_threshold = 0.3

    def _get_beta_schedule(self):
        """获取beta调度表"""
        beta_start = 0.0001
        beta_end = 0.02
        return torch.linspace(beta_start, beta_end, self.n_steps)

    def _get_alpha_schedule(self):
        """计算alpha调度表"""
        betas = self.beta_schedule
        alphas = 1 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        return alphas, alpha_bar

    def fit_conditional(self, X, y, epochs=150):
        """训练条件扩散模型"""
        if len(X) < 5:
            if self.verbose:
                print(f"警告: 样本太少 ({len(X)}个)，无法训练扩散模型")
            return False

        # 标准化
        X_scaled = self.scaler.fit_transform(X)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        y_tensor = torch.FloatTensor(y).reshape(-1, 1).to(self.device)

        # 初始化条件模型
        input_dim = X.shape[1]
        self.model = ConditionalDiffusionModel(input_dim).to(self.device)

        optimizer = optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

        alphas, alpha_bar = self._get_alpha_schedule()
        alphas = alphas.to(self.device)
        alpha_bar = alpha_bar.to(self.device)

        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=min(32, len(X)), shuffle=True)

        best_loss = float('inf')
        patience_counter = 0

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0

            for x0, y0 in dataloader:
                batch_size_actual = x0.shape[0]

                # 随机时间步
                t = torch.randint(0, self.n_steps, (batch_size_actual,), device=self.device)

                # 添加噪声
                noise = torch.randn_like(x0)
                sqrt_alpha_bar = torch.sqrt(alpha_bar[t]).view(-1, 1)
                sqrt_one_minus_alpha_bar = torch.sqrt(1 - alpha_bar[t]).view(-1, 1)
                xt = sqrt_alpha_bar * x0 + sqrt_one_minus_alpha_bar * noise

                # 预测噪声（带条件）
                predicted_noise = self.model(xt, t, y0)

                loss = nn.MSELoss()(predicted_noise, noise)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(dataloader)
            scheduler.step(avg_loss)

            # 早停
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= 20:
                    if self.verbose:
                        print(f"早停于 epoch {epoch + 1}")
                    break

            if self.verbose and (epoch + 1) % 30 == 0:
                print(f"条件扩散模型 Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")

        return True

    def generate_conditional(self, n_samples, target_class=1, temperature=0.4):
        """条件生成：生成指定类别的样本"""
        if self.model is None:
            raise ValueError("模型未训练，请先调用 fit_conditional()")

        self.model.eval()

        # 从噪声开始
        x = torch.randn(n_samples, self.model.input_dim, device=self.device) * 0.5

        # 条件张量
        y = torch.full((n_samples, 1), target_class, device=self.device, dtype=torch.float)

        alphas, alpha_bar = self._get_alpha_schedule()
        alphas = alphas.to(self.device)
        alpha_bar = alpha_bar.to(self.device)

        # 使用较少的步数进行生成
        generation_steps = min(250, self.n_steps)
        step_interval = self.n_steps // generation_steps

        with torch.no_grad():
            for step_idx in range(generation_steps):
                t = self.n_steps - 1 - step_idx * step_interval
                if t < 0:
                    break

                t_tensor = torch.full((n_samples,), t, device=self.device, dtype=torch.long)

                # 多次采样求平均
                n_predictions = 3
                predicted_noise_sum = 0
                for _ in range(n_predictions):
                    predicted_noise_sum += self.model(x, t_tensor, y)
                predicted_noise = predicted_noise_sum / n_predictions

                # 温度控制
                predicted_noise = predicted_noise / temperature

                if t > 0:
                    alpha_t = alphas[t]
                    alpha_bar_t = alpha_bar[t]
                    beta_t = 1 - alpha_t

                    x = (1 / torch.sqrt(alpha_t)) * (x - (beta_t / torch.sqrt(1 - alpha_bar_t)) * predicted_noise)
                    x = x + torch.sqrt(beta_t) * torch.randn_like(x) * 0.7
                else:
                    x = (1 / torch.sqrt(alphas[t])) * (
                                x - ((1 - alphas[t]) / torch.sqrt(1 - alpha_bar[t])) * predicted_noise)

        return self.scaler.inverse_transform(x.cpu().numpy())

    def generate_boundary_samples_for_both_classes(self, X_train, y_train, temp_model=None):
        """
        为两类样本都生成边界样本
        返回：生成的flaky样本和non-flaky样本
        """
        from sklearn.ensemble import RandomForestClassifier

        # 如果没有提供模型，训练一个临时模型
        if temp_model is None:
            temp_model = RandomForestClassifier(n_estimators=100, random_state=42)
            temp_model.fit(X_train, y_train)

        # 获取预测概率
        proba = temp_model.predict_proba(X_train)[:, 1]

        # 选择边界样本（概率在0.2-0.8之间）
        boundary_mask = (proba > 0.2) & (proba < 0.8)
        boundary_samples = X_train[boundary_mask]
        boundary_labels = y_train[boundary_mask]

        # 分别获取两类的边界样本
        minority_boundary = boundary_samples[boundary_labels == 1]  # flaky
        majority_boundary = boundary_samples[boundary_labels == 0]  # non-flaky

        if self.verbose:
            print(f"边界区域 - Flaky样本数: {len(minority_boundary)}, Non-Flaky样本数: {len(majority_boundary)}")

        # 如果边界样本太少，使用全部样本
        if len(minority_boundary) < 5:
            if self.verbose:
                print("Flaky边界样本太少，使用全部Flaky样本")
            minority_boundary = X_train[y_train == 1]

        if len(majority_boundary) < 5:
            if self.verbose:
                print("Non-Flaky边界样本太少，使用全部Non-Flaky样本")
            majority_boundary = X_train[y_train == 0]

        # 计算需要生成的数量（目标：两类数量相等）
        n_minority = len(X_train[y_train == 1])
        n_majority = len(X_train[y_train == 0])
        target_size = max(n_minority, n_majority)

        n_to_generate_minority = target_size - n_minority
        n_to_generate_majority = target_size - n_majority

        # 限制生成数量，避免过生成
        max_generation_ratio = 1  # 最多生成原始样本数的2倍
        n_to_generate_minority = min(n_to_generate_minority, n_minority * max_generation_ratio)
        n_to_generate_majority = min(n_to_generate_majority, n_majority * max_generation_ratio)

        generated_minority = np.array([])
        generated_majority = np.array([])

        # 生成flaky样本
        if n_to_generate_minority > 0:
            if self.verbose:
                print(f"\n训练Flaky类扩散模型 ({len(minority_boundary)} 个边界样本)...")

            # 训练flaky类的条件模型
            success = self.fit_conditional(minority_boundary, np.ones(len(minority_boundary)), epochs=300)

            if success and n_to_generate_minority > 0:
                generated_minority = self.generate_conditional(
                    n_to_generate_minority,
                    target_class=1,
                    temperature=0.4
                )
                if self.verbose:
                    print(f"生成 {len(generated_minority)} 个Flaky边界样本")

        # 生成non-flaky样本
        if n_to_generate_majority > 0:
            if self.verbose:
                print(f"\n训练Non-Flaky类扩散模型 ({len(majority_boundary)} 个边界样本)...")

            # 重新初始化模型（训练non-flaky类）
            self.model = None
            self.scaler = StandardScaler()

            success = self.fit_conditional(majority_boundary, np.zeros(len(majority_boundary)), epochs=200)

            if success and n_to_generate_majority > 0:
                generated_majority = self.generate_conditional(
                    n_to_generate_majority,
                    target_class=0,
                    temperature=0.4
                )
                if self.verbose:
                    print(f"生成 {len(generated_majority)} 个Non-Flaky边界样本")

        return generated_minority, generated_majority

    def generate_balanced_data_both_classes(self, X, y, target_class=1):
        """
        同时增强两类样本，使两类数量平衡
        """
        # 分离两类样本
        X_minority = X[y == target_class]
        X_majority = X[y != target_class]

        n_minority = len(X_minority)
        n_majority = len(X_majority)

        if self.verbose:
            print(f"\n原始数据分布:")
            print(f"  Flaky (class {target_class}): {n_minority}")
            print(f"  Non-Flaky (class {1 - target_class}): {n_majority}")
            print(f"  不平衡比例: {n_majority / n_minority:.2f}:1")

        # 如果样本太少，使用SMOTE
        if n_minority < 5 or n_majority < 5:
            if self.verbose:
                print(f"样本太少，使用SMOTE")
            smote = SMOTE(random_state=42)
            X_resampled, y_resampled = smote.fit_resample(X, y)
            return X_resampled, y_resampled

        # 训练临时RF模型找边界
        if self.verbose:
            print("\n训练临时模型识别边界样本...")
        temp_rf = RandomForestClassifier(n_estimators=100, random_state=42)
        temp_rf.fit(X, y)

        # 生成边界样本（两类都生成）
        generated_minority, generated_majority = self.generate_boundary_samples_for_both_classes(X, y, temp_rf)

        # 合并数据
        X_balanced = X.copy()
        y_balanced = y.copy()

        if len(generated_minority) > 0:
            X_balanced = np.vstack([X_balanced, generated_minority])
            y_balanced = np.hstack([y_balanced, np.ones(len(generated_minority)) * target_class])

        if len(generated_majority) > 0:
            X_balanced = np.vstack([X_balanced, generated_majority])
            y_balanced = np.hstack([y_balanced, np.zeros(len(generated_majority))])

        if self.verbose:
            final_minority = np.sum(y_balanced == target_class)
            final_majority = np.sum(y_balanced != target_class)
            print(f"\n平衡后数据分布:")
            print(f"  Flaky: {final_minority}")
            print(f"  Non-Flaky: {final_majority}")
            print(f"  总样本数: {len(X_balanced)}")

        return X_balanced, y_balanced


# ==================== 原有函数 ====================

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
    filter_data = data[['cross_validation', 'balance_type', 'classifier', 'features_structure']]
    filter_data = filter_data.drop_duplicates()
    df_columns = ['cross_validation', 'balance_type', 'classifier', "features_structure",
                  "project", "TP", "FN", "FP", "TN", "Precision", "Recall", "F1"]
    result = pd.DataFrame(columns=df_columns)

    # add project name to the full result ..
    data_with_project_name = processed_data[['project', 'test_name']]
    updated_data = pd.merge(data, data_with_project_name, on='test_name', how='left')

    for index, row in filter_data.iterrows():
        data_per_result = updated_data[(updated_data['cross_validation'] == row['cross_validation']) &
                                       (updated_data['balance_type'] == row['balance_type']) &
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
                [row['cross_validation'], row['balance_type'], row['classifier'], row['features_structure'], proj, TP,
                 FN, FP, TN, str(round(((Precision) * 100))) + "%",
                 str(round(((Recall) * 100))) + "%", str(round(((F1) * 100))) + "%"], index=result.columns)
            result = pd.concat([result, new_row.to_frame().T], ignore_index=True)

    return result


def predict_RF_crossValidation(data, k, foldType, balance, classifier, mintree, Features_type, result_by_test_name):
    """
    使用交叉验证进行预测
    支持多种平衡方法: SMOTE, undersampling, Diffusion (改进版，同时增强两类)
    """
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

    # 设置阈值（针对改进的扩散模型，使用更低的阈值）
    THRESHOLD = 0.2

    fold_count = 0

    for train_index, test_index in fold.split(data, data_target):
        fold_count += 1
        if balance == "Diffusion":
            print(f"\n=== Fold {fold_count}/{k} ===")

        x_train, x_test = data.iloc[list(train_index)], data.iloc[list(test_index)]
        y_train, y_test = data_target.iloc[list(train_index)], data_target.iloc[list(test_index)]

        # Ensure y_train and y_test are 1D arrays
        y_train = y_train.values.ravel()
        y_test = y_test.values.ravel()

        test_names_as_list = x_test['test_name'].tolist()
        x_train = x_train.drop(columns='test_name')
        x_test = x_test.drop(columns='test_name')

        # 数据平衡处理
        if balance == "Diffusion":
            if fold_count == 1:

            augmenter = ImprovedDiffusionAugmenter(verbose=True)

            # 将数据转换为numpy数组
            X_train_np = x_train.values.astype(np.float32)
            y_train_np = y_train.astype(np.int32)

            # 生成平衡数据（同时增强两类）
            X_balanced, y_balanced = augmenter.generate_balanced_data_both_classes(
                X_train_np, y_train_np,
                target_class=1,  # flaky是正类
            )

            # 转换回DataFrame
            x_train = pd.DataFrame(X_balanced, columns=x_train.columns)
            y_train = y_balanced

        # 使用随机森林分类器
        if classifier == 'RF':
            model = RandomForestClassifier(criterion="entropy", n_estimators=mintree, random_state=42)
        elif classifier == 'DT':
            model = DecisionTreeClassifier(criterion='entropy', max_depth=None, random_state=42)
        elif classifier == 'MLP':
            model = MLPClassifier(hidden_layer_sizes=(13, 13, 13), max_iter=50, random_state=42)
        elif classifier == 'SVM':
            model = svm.SVC(gamma='scale', probability=True, random_state=42)
        elif classifier == 'Ada':
            model = AdaBoostClassifier(n_estimators=100, random_state=42)
        elif classifier == 'NB':
            model = GaussianNB()
        elif classifier == 'KNN':
            model = KNeighborsClassifier(n_neighbors=7)
        else:
            model = RandomForestClassifier(criterion="entropy", n_estimators=mintree, random_state=42)

        final_model = model.fit(x_train, y_train)

        # 使用概率预测并应用阈值
        if hasattr(final_model, "predict_proba"):
            # 获取预测概率
            pred_proba = final_model.predict_proba(x_test)
            # 应用阈值
            preds = (pred_proba[:, 1] >= THRESHOLD).astype(int)
        else:
            preds = final_model.predict(x_test)
            print(f"Warning: {classifier} does not support predict_proba, using default predict")

        actual_status = y_test.tolist()
        for i in range(len(test_names_as_list)):
            new_row = pd.DataFrame([[foldType, balance, mintree, classifier, Features_type, test_names_as_list[i],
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

        # AUC计算
        if hasattr(final_model, "predict_proba"):
            false_positive_rate, true_positive_rate, thresholds = roc_curve(y_test,
                                                                            final_model.predict_proba(x_test)[:, 1])
        else:
            false_positive_rate, true_positive_rate, thresholds = roc_curve(y_test, final_model.predict(x_test))
        auc_scores.append(auc(false_positive_rate, true_positive_rate))

    accuracy, F1, Precision, Recall = get_scores(TN, FP, FN, TP)
    auc_scores = [0 if math.isnan(x) else x for x in auc_scores]
    mean_auc = sum(auc_scores) / k if len(auc_scores) > 0 else 0

    return TN, FP, FN, TP, round((Precision * 100)), round(((Recall) * 100)), round((F1 * 100)), round(
        (mean_auc * 100)), result_by_test_name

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


# ==================== 主程序 ====================

if __name__ == '__main__':
    print("=" * 80)
    print("Flaky Test Prediction with Improved Conditional Diffusion Augmentation")

    warnings.simplefilter("ignore")
    print(os.getcwd())

    # 文件路径
    processed_data = "result/processed_data_with_vocabulary_per_test.csv"
    FlakeFlaggerFeatures = "input_data/FlakeFlaggerFeaturesTypes.csv"

    # vocabulary data _ processed data
    main_data = pd.read_csv(processed_data)
    processed_data = pd.read_csv("result/processed_data.csv")
    FlakeFlaggerFeatures = pd.read_csv("input_data/FlakeFlaggerFeaturesTypes.csv")

    output_dir = "result_1/classification_result/"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    result_by_test_name_columns = ["cross_validation", "balance_type", "numTrees", "classifier", "features_structure",
                                   "test_name", "Matrix_label"]
    df_columns = ["Model", "cross_validation", "balance_type", "numTrees", "features_structure",
                  "num_satsifiedFeatures", "classifier", "TP", "FN", "FP", "TN", "precision", "recall", "F1_score",
                  "AUC"]

    def parse_flakeflagger_representation(flakeflagger_str):
        try:
            if isinstance(flakeflagger_str, str) and flakeflagger_str.strip():
                # 移除方括号和空格，然后分割为数值列表
                flakeflagger_str = flakeflagger_str.replace('[', '').replace(']', '').strip()
                return [float(x) for x in flakeflagger_str.split()]
            else:
                return []
        except Exception as e:
            print(f"Error parsing representation: {e}")
            return []

    flakeflagger_vectors = main_data['flakeflagger_representation'].apply(parse_flakeflagger_representation)

    vector_length = 0
    for vec in flakeflagger_vectors:
        if len(vec) > 0:
            vector_length = len(vec)
            break


    # 创建语义特征DataFrame
    flakeflagger_columns = [f'flakeflagger_{i}' for i in range(vector_length)]
    flakeflagger_df = pd.DataFrame(flakeflagger_vectors.tolist(),
                               columns=flakeflagger_columns,
                               index=main_data.index)

    # 填充NaN值
    flakeflagger_df = flakeflagger_df.fillna(0)

    # 合并特征
    main_data = main_data.drop(columns=['flakeflagger_representation'])
    vocabulary_processed_data = pd.concat([main_data, flakeflagger_df.reindex(main_data.index)], axis=1)

    print(f"数据加载完成，总样本数: {len(vocabulary_processed_data)}")
    print(f"特征维度: {len(vocabulary_processed_data.columns) - 2}")  # 减去flakyStatus和test_name

    ##=========================================================##
    # 参数设置
    k = 10  # number of folds
    fold_type = ["StratifiedKFold"]
    balance = ["Diffusion"]
    classifier = ["RF"]
    treeSize = [250]
    ##=========================================================##

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    result = pd.DataFrame(columns=df_columns)
    result_by_test_name = pd.DataFrame(columns=result_by_test_name_columns)

    print("\n" + "=" * 80)
    print("开始实验（使用改进的条件边界扩散模型）")
    print("=" * 80)

    for mintree in treeSize:
        for fold in fold_type:
            for bal in balance:
                for cl in classifier:
                    only_flakeflagger_data = vocabulary_processed_data[flakeflagger_columns + ['flakyStatus', 'test_name']]

                    # 检查数据分布
                    flaky_count = only_flakeflagger_data['flakyStatus'].sum()
                    non_flaky_count = len(only_flakeflagger_data) - flaky_count

                    print("=" * 80)

                    TN, FP, FN, TP, Precision, Recall, f1, auc_score, result_by_test_name = predict_RF_crossValidation(
                        only_flakeflagger_data, k, fold, bal, cl, mintree, "flakeflagger-Features", result_by_test_name)

                    new_row = pd.Series(["CrossAllProjects", fold, bal, mintree, "flakeflagger-Features",
                                         only_flakeflagger_data.shape[1] - 2, cl, TP, FN, FP, TN, Precision, Recall, f1,
                                         auc_score],
                                        index=result.columns)
                    result = pd.concat([result, new_row.to_frame().T], ignore_index=True)

                    print("\n" + "=" * 80)
                    print("预测结果:")
                    print(f"TP: {TP}, FN: {FN}, FP: {FP}, TN: {TN}")
                    print(f"Precision: {Precision}%, Recall: {Recall}%, F1: {f1}%, AUC: {auc_score}%")
                    print("=" * 80)

                    # 保存结果
                    result_by_test_name.to_csv(output_dir + f'/prediction_result_per_test_{bal}_{cl}.csv',
                                               index=False)
                    result.to_csv(output_dir + f'/prediction_result_{bal}_{cl}.csv', index=False)

                    # 生成混淆矩阵
                    confusion_matrix_by_project = generateConfusionMatrixByProject(result_by_test_name,
                                                                                   processed_data)
                    confusion_matrix_by_project.to_csv(
                        output_dir + f'/prediction_result_by_project_{bal}_{cl}.csv', index=False)

                    print(f"\n结果已保存到: {output_dir}")
                    print("=" * 80)

    print("\n所有实验完成！")
