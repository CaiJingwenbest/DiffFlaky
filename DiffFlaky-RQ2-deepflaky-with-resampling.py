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
from imblearn.over_sampling import SMOTE, RandomOverSampler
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


def simple_oversampling(original_df, sampling_strategy='auto', random_state=42):

    start_time = time.time()

    X = original_df.drop(['flakyStatus'], axis=1)
    y = original_df['flakyStatus']

    oversampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=random_state)
    X_resampled, y_resampled = oversampler.fit_resample(X, y)

    resampled_df = pd.concat([X_resampled, pd.Series(y_resampled, name='flakyStatus')], axis=1)

    oversample_time = time.time() - start_time

    original_counts = y.value_counts().to_dict()
    resampled_counts = y_resampled.value_counts().to_dict()

    print(f"Oversampling completed in {oversample_time:.4f} seconds")
    print(f"Original class distribution: {original_counts}")
    print(f"Resampled class distribution: {resampled_counts}")

    return resampled_df, oversample_time


# 监督对比学习模型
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
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return torch.FloatTensor(self.features[idx]), torch.LongTensor([self.labels[idx]])


# 训练监督对比学习模型
def train_supcon_model(X_train, y_train, input_dim, batch_size=64, epochs=100, lr=0.0005):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 改进的数据标准化
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)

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

    X_scaled = scaler.transform(X)
    X_tensor = torch.FloatTensor(X_scaled).to(device)

    with torch.no_grad():
        features = model(X_tensor).cpu().numpy()

    return features


# %%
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


# %%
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
                               use_supcon=True, use_augmented=True):
    """
    修改后的交叉验证函数，增加use_supcon和use_augmented参数控制是否使用对比学习和数据增强
    测试数据始终使用原始未增强的数据
    当use_augmented=True时，使用过采样代替原来的语义数据增强
    """
    data = data.dropna()
    if "project_y" in data.columns:
        del data["project_y"]
    if "project" in data.columns:
        del data["project"]

    # 保存原始数据用于测试
    original_data = data.copy()

    # 统计过采样总时间
    total_oversample_time = 0.0

    # 新增：数据过采样处理（只增强训练数据）
    if use_augmented:
        print("Applying simple oversampling to training data only...")
        augmented_data, oversample_time = simple_oversampling(
            data,
            sampling_strategy='auto',  # 自动将少数类过采样到与多数类相同数量
            random_state=42
        )
        total_oversample_time += oversample_time
        print(f"Data oversampled from {len(data)} to {len(augmented_data)} samples")
        print(f"Total oversampling time so far: {total_oversample_time:.4f} seconds")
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
        # 训练数据来自过采样后的数据集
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
        pred_probs = final_model.predict_proba(x_test_final)[:, 1]  # 获取正类概率
        # 调整阈值（例如从0.5提高到0.6）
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

    # 输出总的过采样时间
    if use_augmented:
        print(f"\n{'=' * 50}")
        print(f"Total oversampling time for all folds: {total_oversample_time:.4f} seconds")
        print(f"{'=' * 50}\n")

    accuracy, F1, Precision, Recall = get_scores(TN, FP, FN, TP)
    auc_scores = [0 if math.isnan(x) else x for x in auc_scores]
    return TN, FP, FN, TP, round((Precision * 100)), round(((Recall) * 100)), round((F1 * 100)), round(
        ((sum(auc_scores) / k) * 100)), result_by_test_name


# %%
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


# %%
def vexctorizeToken(token):
    vocabulary_vectorizer = CountVectorizer()
    bow_train = vocabulary_vectorizer.fit_transform(token)
    matrix_token = pd.DataFrame(bow_train.toarray(), columns=vocabulary_vectorizer.get_feature_names_out())
    return matrix_token


# %%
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


    semantic_vectors = main_data['semantic_representation'].apply(parse_semantic_representation)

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
    use_supcon = True
    use_augmented = True
    ##=========================================================##

    for ig in minIGList:
        Path(output_dir + "IG_" + str(ig)).mkdir(parents=True, exist_ok=True)
        min_IG = IG_lst[IG_lst["IG"] >= ig]
        keep_minIG = min_IG.features.unique()
        keep_minIG = [x for x in keep_minIG if str(x) != 'nan']
        removed_columns = ['java_keywords', 'javaKeysCounter']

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
                            use_supcon=use_supcon, use_augmented=use_augmented)
                        print(
                            f"TP: {TP}, FN: {FN}, FP: {FP}, TN: {TN}, Precision: {Precision}, Recall: {Recall:.4f}, f1: {f1:.4f}, AUC: {auc_score:.4f}")

                        new_row = pd.Series(["CrossAllProjects", fold, bal, mintree, "Combined-Features", ig,
                                             combined_data.shape[1] - 1, cl, TP, FN, FP, TN, Precision, Recall, f1,
                                             auc_score],
                                            index=result.columns)
                        result = pd.concat([result, new_row.to_frame().T], ignore_index=True)

                        # 保存结果
                        result_by_test_name.to_csv(output_dir + "IG_" + str(ig) + '/prediction_result_per_test.csv',
                                                   index=False)
                        result.to_csv(output_dir + "IG_" + str(ig) + '/prediction_result.csv', index=False)

                        # 生成混淆矩阵
                        confusion_matrix_by_project = generateConfusionMatrixByProject(result_by_test_name,
                                                                                       processed_data)
                        confusion_matrix_by_project.to_csv(
                            output_dir + "IG_" + str(ig) + '/prediction_result_by_project.csv', index=False)
