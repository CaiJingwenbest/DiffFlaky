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


class VAE(nn.Module):

    def __init__(self, input_dim, hidden_dims=[512, 256], latent_dim=32, dropout_rate=0.3):
        super(VAE, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # 编码器网络
        encoder_layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = h_dim

        self.encoder = nn.Sequential(*encoder_layers)

        # 均值和方差层
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_var = nn.Linear(prev_dim, latent_dim)

        # 解码器网络
        decoder_layers = []
        prev_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = h_dim

        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        decoder_layers.append(nn.Tanh())

        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        log_var = self.fc_var(h)
        return mu, log_var

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        recon_x = self.decode(z)
        return recon_x, mu, log_var


class ConditionalVAE(nn.Module):
    """条件VAE（CVAE）"""

    def __init__(self, input_dim, num_classes=2, hidden_dims=[512, 256], latent_dim=32, dropout_rate=0.3):
        super(ConditionalVAE, self).__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.latent_dim = latent_dim

        # 编码器网络
        encoder_layers = []
        prev_dim = input_dim + num_classes
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = h_dim

        self.encoder = nn.Sequential(*encoder_layers)

        # 均值和方差层
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_var = nn.Linear(prev_dim, latent_dim)

        # 解码器网络
        decoder_layers = []
        prev_dim = latent_dim + num_classes
        for h_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = h_dim

        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        decoder_layers.append(nn.Tanh())

        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x, labels):
        label_one_hot = torch.zeros(x.size(0), self.num_classes).to(x.device)
        label_one_hot.scatter_(1, labels.view(-1, 1), 1)
        x_with_labels = torch.cat([x, label_one_hot], dim=1)
        h = self.encoder(x_with_labels)
        mu = self.fc_mu(h)
        log_var = self.fc_var(h)
        return mu, log_var

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, labels):
        label_one_hot = torch.zeros(z.size(0), self.num_classes).to(z.device)
        label_one_hot.scatter_(1, labels.view(-1, 1), 1)
        z_with_labels = torch.cat([z, label_one_hot], dim=1)
        return self.decoder(z_with_labels)

    def forward(self, x, labels):
        mu, log_var = self.encode(x, labels)
        z = self.reparameterize(mu, log_var)
        recon_x = self.decode(z, labels)
        return recon_x, mu, log_var


class VEDataAugmenter:
    """VAE数据增强器"""

    def __init__(self, input_dim=None, latent_dim=32, hidden_dims=[512, 256],
                 conditional=True, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.conditional = conditional
        self.device = device
        self.vae = None
        self.scaler = StandardScaler()

        # 添加时间统计属性
        self.time_stats = {
            'data_preparation': 0,
            'training': 0,
            'generation': 0,
            'postprocessing': 0,
            'total': 0
        }

    def _prepare_data(self, X, y):
        X = X.astype(np.float32)
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = np.clip(X_scaled, -0.95, 0.95)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        y_tensor = torch.LongTensor(y).to(self.device)
        return X_tensor, y_tensor

    def loss_function(self, recon_x, x, mu, log_var):
        recon_loss = nn.MSELoss(reduction='sum')(recon_x, x)
        kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
        total_loss = recon_loss + kl_loss
        return total_loss, recon_loss, kl_loss

    def train(self, X, y, epochs=150, batch_size=64, lr=0.001, verbose=True):
        training_start = time.time()

        if self.input_dim is None:
            self.input_dim = X.shape[1]

        if self.conditional:
            self.vae = ConditionalVAE(
                self.input_dim, num_classes=2,
                hidden_dims=self.hidden_dims,
                latent_dim=self.latent_dim
            ).to(self.device)
        else:
            self.vae = VAE(
                self.input_dim,
                hidden_dims=self.hidden_dims,
                latent_dim=self.latent_dim
            ).to(self.device)

        optimizer = optim.Adam(self.vae.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

        X_tensor, y_tensor = self._prepare_data(X, y)
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        epoch_times = []
        for epoch in range(epochs):
            epoch_start = time.time()
            self.vae.train()
            total_loss = 0

            for batch_x, batch_y in dataloader:
                optimizer.zero_grad()

                if self.conditional:
                    recon_x, mu, log_var = self.vae(batch_x, batch_y)
                else:
                    recon_x, mu, log_var = self.vae(batch_x)

                loss, recon_loss, kl_loss = self.loss_function(recon_x, batch_x, mu, log_var)
                loss = loss / batch_x.size(0)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.vae.parameters(), max_norm=1.0)
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(dataloader)
            scheduler.step(avg_loss)

            epoch_time = time.time() - epoch_start
            epoch_times.append(epoch_time)

            if verbose and (epoch + 1) % 30 == 0:
                print(f'VAE Epoch [{epoch + 1}/{epochs}], Loss: {avg_loss:.4f}, Time: {epoch_time:.2f}s')

        self.time_stats['training'] = time.time() - training_start
        print(f"VAE training completed! Total training time: {self.time_stats['training']:.2f} seconds")
        print(f"Average epoch time: {np.mean(epoch_times):.2f} seconds")

    def generate_samples(self, target_class, n_samples, temperature=1.0):
        generation_start = time.time()
        self.vae.eval()

        generated_samples = []
        batch_size = min(64, n_samples)
        n_batches = (n_samples + batch_size - 1) // batch_size

        with torch.no_grad():
            for batch_idx in range(n_batches):
                current_batch_size = min(batch_size, n_samples - len(generated_samples) * batch_size)
                if current_batch_size <= 0:
                    break

                z = torch.randn(current_batch_size, self.latent_dim).to(self.device) * temperature
                labels = torch.full((current_batch_size,), target_class, dtype=torch.long).to(self.device)

                if self.conditional:
                    fake_data = self.vae.decode(z, labels)
                else:
                    fake_data = self.vae.decode(z)

                generated_samples.append(fake_data.cpu().numpy())

        if generated_samples:
            generated_samples = np.vstack(generated_samples)

            if len(generated_samples) != n_samples:
                if len(generated_samples) < n_samples:
                    needed = n_samples - len(generated_samples)
                    additional = np.repeat(generated_samples[-1:], needed, axis=0)
                    generated_samples = np.vstack([generated_samples, additional])
                else:
                    generated_samples = generated_samples[:n_samples]

            self.time_stats['generation'] = time.time() - generation_start
            return generated_samples
        else:
            self.time_stats['generation'] = time.time() - generation_start
            return np.array([])

    def augment_data(self, X, y, augmentation_factor=1.0, flaky_boost=1.5, temperature=1.0):
        total_start = time.time()

        print("=" * 60)
        print("Training VAE for data augmentation...")
        print("=" * 60)

        # 数据准备时间
        data_prep_start = time.time()
        X = X.astype(np.float32) if not isinstance(X, np.ndarray) else X
        y = y.astype(np.int32) if not isinstance(y, np.ndarray) else y
        self.time_stats['data_preparation'] = time.time() - data_prep_start

        # 训练VAE
        self.train(X, y, epochs=150, verbose=True)

        augmented_features = []
        augmented_labels = []

        print(f"\nOriginal class distribution: class0={np.sum(y == 0)}, class1={np.sum(y == 1)}")

        # 生成样本
        generation_total_start = time.time()
        for class_value in [0, 1]:
            n_original_class = np.sum(y == class_value)
            n_generate = int(n_original_class * augmentation_factor)
            if class_value == 1:
                n_generate = int(n_generate * flaky_boost)

            print(f"Class {class_value}: original={n_original_class}, to_generate={n_generate}")

            if n_generate > 0:
                generated_samples = self.generate_samples(class_value, n_generate, temperature)

                if len(generated_samples) > 0:
                    augmented_features.append(generated_samples)
                    augmented_labels.append(np.array([class_value] * len(generated_samples)))
                    print(
                        f"Generated {len(generated_samples)} samples for class {class_value} in {self.time_stats['generation']:.2f}s")

        self.time_stats['generation_total'] = time.time() - generation_total_start

        # 后处理时间
        postprocess_start = time.time()
        if augmented_features:
            augmented_features = np.vstack(augmented_features)
            augmented_labels = np.hstack(augmented_labels)

            X_original = X if isinstance(X, np.ndarray) else np.array(X)
            y_original = y if isinstance(y, np.ndarray) else np.array(y)

            X_augmented = np.vstack([X_original, augmented_features])
            y_augmented = np.hstack([y_original, augmented_labels])

            indices = np.random.permutation(len(X_augmented))
            X_augmented = X_augmented[indices]
            y_augmented = y_augmented[indices]

            self.time_stats['postprocessing'] = time.time() - postprocess_start

            print(f"\nAugmentation completed! Original: {len(X_original)}, Augmented: {len(X_augmented)}")
            print(f"New distribution: class0={np.sum(y_augmented == 0)}, class1={np.sum(y_augmented == 1)}")
        else:
            self.time_stats['postprocessing'] = time.time() - postprocess_start
            X_augmented, y_augmented = X, y

        self.time_stats['total'] = time.time() - total_start

        # 打印详细时间统计
        print("\n" + "=" * 60)
        print("VAE Augmentation Time Statistics")
        print("=" * 60)
        print(f"Data Preparation:      {self.time_stats['data_preparation']:.2f} seconds")
        print(
            f"VAE Training:          {self.time_stats['training']:.2f} seconds ({self.time_stats['training'] / 60:.2f} minutes)")
        print(f"Sample Generation:     {self.time_stats['generation_total']:.2f} seconds")
        print(f"Postprocessing:        {self.time_stats['postprocessing']:.2f} seconds")
        print(
            f"Total Time:            {self.time_stats['total']:.2f} seconds ({self.time_stats['total'] / 60:.2f} minutes)")
        print("=" * 60)

        return X_augmented, y_augmented


def vae_based_augmentation(original_df, augmentation_factor=1, flaky_boost=1.5,
                           latent_dim=32, conditional=True, temperature=1.0):
    """使用VAE进行数据增强"""
    total_start = time.time()

    print("=" * 60)
    print("Starting VAE-based data augmentation...")
    print("=" * 60)
    print(f"Original dataset size: {len(original_df)}")

    if 'flakyStatus' in original_df.columns:
        y = original_df['flakyStatus'].values
        X = original_df.drop(['flakyStatus', 'test_name'], axis=1).values
    else:
        raise ValueError("DataFrame must contain 'flakyStatus' column")

    feature_columns = [col for col in original_df.columns if col not in ['flakyStatus', 'test_name']]
    X = X.astype(np.float32)
    y = y.astype(np.int32)

    augmenter = VEDataAugmenter(
        input_dim=X.shape[1],
        latent_dim=latent_dim,
        conditional=conditional
    )

    X_augmented, y_augmented = augmenter.augment_data(
        X, y, augmentation_factor, flaky_boost, temperature
    )

    # 创建DataFrame
    df_creation_start = time.time()
    augmented_df = pd.DataFrame(X_augmented, columns=feature_columns)
    augmented_df['flakyStatus'] = y_augmented

    original_test_names = original_df['test_name'].tolist()
    n_original = len(original_df)
    n_augmented = len(augmented_df) - n_original

    test_names = original_test_names.copy()
    if n_augmented > 0:
        test_names.extend([f'VAE_generated_{i}' for i in range(n_augmented)])
    augmented_df['test_name'] = test_names

    augmented_df = shuffle(augmented_df).reset_index(drop=True)
    df_creation_time = time.time() - df_creation_start

    total_time = time.time() - total_start

    return augmented_df, augmenter.time_stats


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


class FlakyDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return torch.FloatTensor(self.features[idx]), torch.LongTensor([self.labels[idx]])


def train_supcon_model(X_train, y_train, input_dim, batch_size=64, epochs=100, lr=0.0005):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)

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
        if (epoch + 1) % 20 == 0:
            print(f'SupCon Epoch [{epoch + 1}/{epochs}], Loss: {total_loss / len(train_loader):.4f}')

    return model, scaler


def extract_supcon_features(model, scaler, X):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    X_scaled = scaler.transform(X)
    X_tensor = torch.FloatTensor(X_scaled).to(device)

    with torch.no_grad():
        features = model(X_tensor).cpu().numpy()

    return features


def get_scores(tn, fp, fn, tp):
    if tp == 0:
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


def predict_RF_crossValidation(data, k, foldType, balance, classifier, mintree, Features_type, ig, result_by_test_name,
                               use_supcon=True, use_augmented=True,
                               vae_latent_dim=32, vae_conditional=True, vae_temperature=1.0):
    cv_start_time = time.time()

    data = data.dropna()
    if "project_y" in data.columns:
        del data["project_y"]
    if "project" in data.columns:
        del data["project"]

    original_data = data.copy()

    vae_time_stats = None
    augmentation_time = 0

    if use_augmented:
        print("\n" + "=" * 60)
        print("Applying VAE-based data augmentation...")
        print("=" * 60)

        aug_start = time.time()
        augmented_data, vae_time_stats = vae_based_augmentation(
            data,
            augmentation_factor=2,
            flaky_boost=1.5,
            latent_dim=vae_latent_dim,
            conditional=vae_conditional,
            temperature=vae_temperature
        )
        augmentation_time = time.time() - aug_start
    else:
        augmented_data = data

    data_target = augmented_data[['flakyStatus']]
    data_features = augmented_data.drop(['flakyStatus'], axis=1)

    if foldType == "KFold":
        fold = KFold(n_splits=k, shuffle=True)
    else:
        fold = StratifiedKFold(n_splits=k, shuffle=True)

    auc_scores = []
    TN = FP = FN = TP = 0

    fold_start_time = time.time()

    for fold_idx, (train_index, test_index) in enumerate(fold.split(original_data, original_data['flakyStatus'])):
        fold_start = time.time()

        x_train = data_features.iloc[list(train_index)]
        y_train = data_target.iloc[list(train_index)]
        x_test = original_data.drop(['flakyStatus'], axis=1).iloc[list(test_index)]
        y_test = original_data[['flakyStatus']].iloc[list(test_index)]

        y_train = y_train.values.ravel()
        y_test = y_test.values.ravel()

        test_names_as_list = x_test['test_name'].tolist()
        x_train_no_names = x_train.drop(columns='test_name')
        x_test_no_names = x_test.drop(columns='test_name')

        supcon_time = 0
        if use_supcon:
            try:
                supcon_start = time.time()
                supcon_model, scaler = train_supcon_model(x_train_no_names.values, y_train, x_train_no_names.shape[1])
                x_train_final = extract_supcon_features(supcon_model, scaler, x_train_no_names.values)
                x_test_final = extract_supcon_features(supcon_model, scaler, x_test_no_names.values)
                supcon_time = time.time() - supcon_start
                print(f"Fold {fold_idx + 1}: Using SupCon features (took {supcon_time:.2f}s)")
            except Exception as e:
                print(f"SupCon failed: {e}, using original features")
                x_train_final = x_train_no_names.values
                x_test_final = x_test_no_names.values
        else:
            x_train_final = x_train_no_names.values
            x_test_final = x_test_no_names.values

        if classifier == 'DT':
            model = DecisionTreeClassifier(criterion='entropy', max_depth=None)
        elif classifier == 'RF':
            model = RandomForestClassifier(criterion="entropy", n_estimators=mintree)
        elif classifier == 'MLP':
            model = MLPClassifier(hidden_layer_sizes=(13, 13, 13), max_iter=500)
        elif classifier == 'SVM':
            model = svm.SVC(gamma='scale', probability=True)
        elif classifier == 'Ada':
            model = AdaBoostClassifier(n_estimators=100, random_state=0)
        elif classifier == 'NB':
            model = GaussianNB()
        elif classifier == 'KNN':
            model = KNeighborsClassifier(n_neighbors=7)
        elif classifier == 'XGBoost':
            model = XGBClassifier(eval_metric='logloss')

        train_start = time.time()
        final_model = model.fit(x_train_final, y_train)
        train_time = time.time() - train_start

        pred_probs = final_model.predict_proba(x_test_final)[:, 1]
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

        fpr, tpr, thresholds = roc_curve(y_test, pred_probs)
        auc_scores.append(auc(fpr, tpr))

        fold_time = time.time() - fold_start
        print(f"Fold {fold_idx + 1} completed in {fold_time:.2f} seconds")

    total_cv_time = time.time() - cv_start_time
    folds_time = time.time() - fold_start_time

    accuracy, F1, Precision, Recall = get_scores(TN, FP, FN, TP)
    auc_scores = [0 if math.isnan(x) else x for x in auc_scores]

    # 打印详细时间统计
    print("\n" + "=" * 60)
    print("Cross-Validation Time Statistics")
    print("=" * 60)
    if use_augmented and vae_time_stats:
        print(f"Total CV Time:          {total_cv_time:.2f} seconds ({total_cv_time / 60:.2f} minutes)")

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


# 主程序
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

    semantic_columns = [f'semantic_{i}' for i in range(vector_length)]
    semantic_df = pd.DataFrame(semantic_vectors.tolist(),
                               columns=semantic_columns,
                               index=main_data.index)
    semantic_df = semantic_df.fillna(0)

    tokenOnly = vexctorizeToken(main_data['tokenList'])
    main_data = main_data.drop(columns=['tokenList', 'semantic_representation'])
    vocabulary_processed_data = pd.concat([main_data, tokenOnly.reindex(main_data.index),
                                           semantic_df.reindex(main_data.index)], axis=1)

    # 参数设置
    k = 10
    fold_type = ["StratifiedKFold"]
    balance = ["SMOTE"]
    classifier = ["XGBoost"]
    treeSize = [250]
    minIGList = [0.01]
    use_supcon = True
    use_augmented = True
    vae_latent_dim = 32
    vae_conditional = True
    vae_temperature = 1.0

    for ig in minIGList:
        Path(output_dir + "IG_" + str(ig)).mkdir(parents=True, exist_ok=True)
        min_IG = IG_lst[IG_lst["IG"] >= ig]
        keep_minIG = min_IG.features.unique()
        keep_minIG = [x for x in keep_minIG if str(x) != 'nan']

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
                        combined_features = list(FlakeFlaggerFeatures.allFeatures.unique()) + semantic_columns + [
                            "flakyStatus", "test_name"]
                        combined_data = get_only_specific_columns_V1(vocabulary_processed_data_full,
                                                                     combined_features,
                                                                     ["flakyStatus", "test_name"])

                        TN, FP, FN, TP, Precision, Recall, f1, auc_score, result_by_test_name = predict_RF_crossValidation(
                            combined_data, k, fold, bal, cl, mintree, "Combined-Features", ig, result_by_test_name,
                            use_supcon=use_supcon, use_augmented=use_augmented,
                            vae_latent_dim=vae_latent_dim, vae_conditional=vae_conditional,
                            vae_temperature=vae_temperature)

                        print(f"TP: {TP}, FN: {FN}, FP: {FP}, TN: {TN}")
                        print(f"Precision: {Precision}%, Recall: {Recall}%, f1: {f1}%, AUC: {auc_score}%")

                        new_row = pd.Series(["CrossAllProjects", fold, bal, mintree, "Combined-Features", ig,
                                             combined_data.shape[1] - 1, cl, TP, FN, FP, TN, Precision, Recall, f1,
                                             auc_score],
                                            index=result.columns)
                        result = pd.concat([result, new_row.to_frame().T], ignore_index=True)

                        result_by_test_name.to_csv(output_dir + "IG_" + str(ig) + '/prediction_result_per_test.csv',
                                                   index=False)
                        result.to_csv(output_dir + "IG_" + str(ig) + '/prediction_result.csv', index=False)

                        confusion_matrix_by_project = generateConfusionMatrixByProject(result_by_test_name,
                                                                                       processed_data)
                        confusion_matrix_by_project.to_csv(
                            output_dir + "IG_" + str(ig) + '/prediction_result_by_project.csv', index=False)
