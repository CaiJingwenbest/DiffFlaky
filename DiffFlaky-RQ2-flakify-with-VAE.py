import os
import random
import time
import sys
import gc
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import numpy
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from PIL.ImageOps import mirror
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from transformers import AdamW, AutoTokenizer, AutoModel, AutoConfig
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import train_test_split

from torch import optim
from torch.nn import functional as F


# setting the seed for reproducibility
def set_deterministic(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


# 定义VAE模型
class VAE(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, latent_dim=128):
        super(VAE, self).__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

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


def vae_loss(recon_x, x, mu, logvar):
    MSE = F.mse_loss(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return MSE + KLD


def augment_with_vae(X_train, y_train, tokenizer, auto_model, device):
    start_time = time.time()

    # 分离少数类和多数类
    minority_class = 1  # flaky tests
    majority_class = 0  # non-flaky tests

    X_minority = X_train[y_train == minority_class]
    X_majority = X_train[y_train == majority_class]

    print(f"Original class distribution:")
    print(f"  Majority class (non-flaky): {len(X_majority)} samples")
    print(f"  Minority class (flaky): {len(X_minority)} samples")

    if len(X_minority) == 0:
        print("Warning: No minority class samples found for augmentation")
        return X_train, y_train, 0

    # 计算需要生成的样本数量（使少数类与多数类数量相等）
    target_minority_count = len(X_majority)
    num_needed_samples = target_minority_count - len(X_minority)

    if num_needed_samples <= 0:
        print("Minority class already has enough samples, no augmentation needed")
        return X_train, y_train, 0

    print(f"Need to generate {num_needed_samples} samples to balance the dataset")

    # 获取CodeBERT嵌入
    print(f"Generating embeddings for {len(X_minority)} minority samples...")
    embeddings = []
    batch_size = 4

    auto_model = auto_model.to(device)
    auto_model.eval()

    with torch.no_grad():
        for i in range(0, len(X_minority), batch_size):
            batch_texts = X_minority.iloc[i:i + batch_size].tolist()
            tokens = tokenizer.batch_encode_plus(
                batch_texts,
                max_length=510,
                pad_to_max_length=True,
                truncation=True,
                return_tensors='pt'
            )
            input_ids = tokens['input_ids'].to(device)
            attention_mask = tokens['attention_mask'].to(device)

            # 获取[CLS] token的嵌入
            outputs = auto_model(input_ids, attention_mask=attention_mask)
            cls_embeddings = outputs[1]  # [CLS] token representation
            embeddings.append(cls_embeddings.cpu())

    if len(embeddings) == 0:
        print("Warning: No embeddings generated")
        return X_train, y_train, 0

    embeddings = torch.cat(embeddings, dim=0)

    embeddings_mean = embeddings.mean(dim=0, keepdim=True)
    embeddings_std = embeddings.std(dim=0, keepdim=True) + 1e-8
    embeddings_normalized = (embeddings - embeddings_mean) / embeddings_std

    input_dim = embeddings.shape[1]
    vae = VAE(input_dim).to(device)
    optimizer_vae = optim.Adam(vae.parameters(), lr=1e-3, weight_decay=1e-5)

    vae.train()
    num_epochs = 100
    batch_size_vae = 16

    print("Training VAE...")
    for epoch in range(num_epochs):
        total_loss = 0
        num_batches = 0
        for i in range(0, len(embeddings_normalized), batch_size_vae):
            batch_emb = embeddings_normalized[i:i + batch_size_vae].to(device)
            optimizer_vae.zero_grad()
            recon_batch, mu, logvar = vae(batch_emb)
            loss = vae_loss(recon_batch, batch_emb, mu, logvar)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
            total_loss += loss.item()
            num_batches += 1
            optimizer_vae.step()

        if (epoch + 1) % 20 == 0:
            avg_loss = total_loss / max(num_batches, 1)
            print(f"VAE Epoch {epoch + 1}/{num_epochs}, Avg Loss: {avg_loss:.4f}")

    vae.eval()
    num_generated = 0
    generated_embeddings_normalized = []

    print(f"Generating {num_needed_samples} new samples...")

    with torch.no_grad():
        while num_generated < num_needed_samples:
            batch_generate = min(32, num_needed_samples - num_generated)

            z_random = torch.randn(batch_generate, 128).to(device)
            generated_batch_norm = vae.decode(z_random)
            generated_embeddings_normalized.append(generated_batch_norm.cpu())

            num_generated += batch_generate

    generated_embeddings_normalized = torch.cat(generated_embeddings_normalized, dim=0)

    if len(generated_embeddings_normalized) > num_needed_samples:
        generated_embeddings_normalized = generated_embeddings_normalized[:num_needed_samples]

    generated_embeddings = generated_embeddings_normalized * embeddings_std + embeddings_mean

    X_augmented = X_train.copy()
    y_augmented = y_train.copy()

    embeddings_cpu = embeddings.cpu()

    print("Mapping generated embeddings back to text samples...")
    for i in range(len(generated_embeddings)):
        similarities = torch.cosine_similarity(generated_embeddings[i].unsqueeze(0), embeddings_cpu)

        k = min(5, len(similarities))
        top_k_values, top_k_indices = torch.topk(similarities, k)

        probs = F.softmax(top_k_values, dim=0)
        selected_idx_in_topk = torch.multinomial(probs, 1).item()
        most_similar_idx = top_k_indices[selected_idx_in_topk].item()

        X_augmented = pd.concat([X_augmented, pd.Series([X_minority.iloc[most_similar_idx]])], ignore_index=True)
        y_augmented = pd.concat([y_augmented, pd.Series([minority_class])], ignore_index=True)

    augmentation_time = time.time() - start_time

    # 打印最终结果
    final_minority_count = len(y_augmented[y_augmented == minority_class])
    final_majority_count = len(y_augmented[y_augmented == majority_class])

    print(f"\nVAE data augmentation completed in {augmentation_time:.2f} seconds")
    print(f"Generated {num_needed_samples} new samples for minority class")
    print(f"Final class distribution:")
    print(f"  Majority class (non-flaky): {final_majority_count} samples")
    print(f"  Minority class (flaky): {final_minority_count} samples")
    print(f"Dataset is now perfectly balanced!")

    return X_augmented, y_augmented, augmentation_time


def sampling_original(X_train, y_train, X_valid, y_valid):
    oversampling = RandomOverSampler(
        sampling_strategy='minority', random_state=49)
    x_train = X_train.values.reshape(-1, 1)
    y_train = y_train.values.reshape(-1, 1)
    x_val = X_valid.values.reshape(-1, 1)
    y_val = y_valid.values.reshape(-1, 1)

    x_train, y_train = oversampling.fit_resample(x_train, y_train)
    x_val, y_val = oversampling.fit_resample(x_val, y_val)
    x_train = pd.Series(x_train.ravel())
    y_train = pd.Series(y_train.ravel())
    x_val = pd.Series(x_val.ravel())
    y_val = pd.Series(y_val.ravel())

    return x_train, y_train, x_val, y_val


def sampling_with_vae(X_train, y_train, X_valid, y_valid, tokenizer, auto_model, device, use_vae=True):
    if use_vae:
        X_train_aug, y_train_aug, vae_time = augment_with_vae(X_train, y_train, tokenizer, auto_model, device)

        oversampling = RandomOverSampler(sampling_strategy='minority', random_state=49)
        x_val = X_valid.values.reshape(-1, 1)
        y_val = y_valid.values.reshape(-1, 1)
        x_val, y_val = oversampling.fit_resample(x_val, y_val)
        X_valid = pd.Series(x_val.ravel())
        y_valid = pd.Series(y_val.ravel())

        return X_train_aug, y_train_aug, X_valid, y_valid, vae_time
    else:
        X_train_orig, y_train_orig, X_valid_orig, y_valid_orig = sampling_original(X_train, y_train, X_valid, y_valid)
        return X_train_orig, y_train_orig, X_valid_orig, y_valid_orig, 0


# specify GPU
device = torch.device("cuda")

# read the parameters
dataset_path = "../dataset/FlakeFlagger/filtered_Flakify_FlakeFlagger_dataset_with_semantic.csv"
model_weights_path = "../dataset/FlakeFlagger/Flakify_FlakeFlagger_VAE_model.pt"
results_file = "../results/VAE/Flakify_cross_validation_results_on_FlakeFlagger_dataset.csv"
detailed_results_file = "../results/VAE/detailed_test_results.csv"
project_summary_file = "../results/VAE/project_prediction_summary.csv"

df = pd.read_csv(dataset_path)
input_data = df['final_code']
target_data = df['flaky']
project_names = df['project']
class_names = df.get('class_name', pd.Series([''] * len(df)))
test_names = df.get('test_name', pd.Series([''] * len(df)))

nan_indices = input_data[input_data.isna()].index.union(target_data[target_data.isna()].index)
input_data = input_data.drop(nan_indices)
target_data = target_data.drop(nan_indices)
project_names = project_names.drop(nan_indices)
class_names = class_names.drop(nan_indices)
test_names = test_names.drop(nan_indices)

# define CodeBERT model
model_name = "../codebert-base"
model_config = AutoConfig.from_pretrained(model_name, return_dict=False, output_hidden_states=True)
tokenizer = AutoTokenizer.from_pretrained(model_name)
auto_model = AutoModel.from_pretrained(model_name, config=model_config)


# define neural network for CodeBERT fine-tuning
class BERT_Arch(nn.Module):
    def __init__(self, bert):
        super(BERT_Arch, self).__init__()
        self.bert = bert
        self.dropout = nn.Dropout(0.1)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(768, 512)
        self.fc2 = nn.Linear(512, 2)
        self.softmax = nn.LogSoftmax(dim=-1)

    def forward(self, sent_id, mask):
        cls_hs = self.bert(sent_id, attention_mask=mask)[1]
        fc1_output = self.fc1(cls_hs)
        relu_output = self.relu(fc1_output)
        dropout_output = self.dropout(relu_output)
        fc2_output = self.fc2(dropout_output)
        final_output = self.softmax(fc2_output)
        return final_output


# tokenize and convert functions
def tokenize_data(train_text, val_text, test_text):
    tokens_train = tokenizer.batch_encode_plus(
        train_text.tolist(),
        max_length=510,
        pad_to_max_length=True,
        truncation=True)
    tokens_val = tokenizer.batch_encode_plus(
        val_text.tolist(),
        max_length=510,
        pad_to_max_length=True,
        truncation=True)
    tokens_test = tokenizer.batch_encode_plus(
        test_text.tolist(),
        max_length=510,
        pad_to_max_length=True,
        truncation=True)
    return tokens_train, tokens_val, tokens_test


def text_to_tensors(tokens_train, tokens_val, tokens_test):
    train_seq = torch.tensor(tokens_train['input_ids'])
    train_mask = torch.tensor(tokens_train['attention_mask'])
    val_seq = torch.tensor(tokens_val['input_ids'])
    val_mask = torch.tensor(tokens_val['attention_mask'])
    test_seq = torch.tensor(tokens_test['input_ids'])
    test_mask = torch.tensor(tokens_test['attention_mask'])
    return train_seq, train_mask, val_seq, val_mask, test_seq, test_mask


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    numpy.random.seed(worker_seed)
    random.seed(worker_seed)


g = torch.Generator()
seed = 42
set_deterministic(seed)


def data_loaders(train_seq, train_mask, train_y, val_seq, val_mask, val_y):
    batch_size = 2
    train_data = TensorDataset(train_seq, train_mask, train_y)
    train_sampler = RandomSampler(train_data)
    train_dataloader = DataLoader(
        train_data, sampler=train_sampler, batch_size=batch_size, worker_init_fn=seed_worker)
    val_data = TensorDataset(val_seq, val_mask, val_y)
    val_sampler = SequentialSampler(val_data)
    val_dataloader = DataLoader(val_data, sampler=val_sampler, batch_size=batch_size, worker_init_fn=seed_worker)
    return train_dataloader, val_dataloader


def train(model, train_dataloader, optimizer, cross_entropy, device):
    model.train()
    total_loss = 0
    for step, batch in enumerate(train_dataloader):
        if step % 50 == 0 and not step == 0:
            print('  Batch {:>5,}  of  {:>5,}.'.format(step, len(train_dataloader)))
        batch = [r.to(device) for r in batch]
        sent_id, mask, labels = batch
        model.zero_grad()
        preds = model(sent_id, mask)
        loss = cross_entropy(preds, labels.long())
        total_loss = total_loss + loss.item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    avg_loss = total_loss / len(train_dataloader)
    return avg_loss


def evaluate(model, val_dataloader, cross_entropy, device):
    model.eval()
    total_loss = 0
    for step, batch in enumerate(val_dataloader):
        if step % 50 == 0 and not step == 0:
            print('  Batch {:>5,}  of  {:>5,}.'.format(step, len(val_dataloader)))
        batch = [t.to(device) for t in batch]
        sent_id, mask, labels = batch
        with torch.no_grad():
            preds = model(sent_id, mask)
            loss = cross_entropy(preds, labels.long())
            total_loss = total_loss + loss.item()
    avg_loss = total_loss / len(val_dataloader)
    return avg_loss


def give_test_data_in_chunks(model, x_test, tokenizer, device):
    n = max(1, len(x_test) // 50)
    preds_chunks = None
    for g, x_test_chunk in x_test.groupby(np.arange(len(x_test)) // n):
        tokens_test = tokenizer.batch_encode_plus(
            x_test_chunk.tolist(), max_length=500, pad_to_max_length=True, truncation=True)
        test_seq = torch.tensor(tokens_test['input_ids'])
        test_mask = torch.tensor(tokens_test['attention_mask'])
        preds_chunk = model(test_seq.to(device), test_mask.to(device))
        preds_chunk = preds_chunk.detach().cpu().numpy()
        preds_chunks = preds_chunk if preds_chunks is None else np.append(
            preds_chunks, preds_chunk, axis=0)
        preds = np.argmax(preds_chunks, axis=1)
    return preds


execution_time = time.time()
print("Start time of the experiment", execution_time)

# 创建checkpoint目录
checkpoint_dir = "../checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)

skf = StratifiedKFold(n_splits=10, shuffle=False)
TN = FP = FN = TP = 0
fold_number = 0
fold_times = []
all_predictions = []
all_actuals = []
all_projects = []
all_class_names = []
all_test_names = []

for train_index, test_index in skf.split(input_data, target_data):
    fold_start_time = time.time()

    # 为每个fold重新加载模型
    auto_model = AutoModel.from_pretrained(model_name, config=model_config)

    print(f"\n{'=' * 50}")
    print(f"NOW IN FOLD NUMBER {fold_number}")
    print(f"{'=' * 50}")

    X_train, X_test = input_data.iloc[list(train_index)], input_data.iloc[list(test_index)]
    y_train, y_test = target_data.iloc[list(train_index)], target_data.iloc[list(test_index)]

    # 保存测试集的元数据
    test_projects = project_names.iloc[list(test_index)]
    test_class_names = class_names.iloc[list(test_index)]
    test_test_names = test_names.iloc[list(test_index)]

    X_train, X_valid, y_train, y_valid = train_test_split(X_train, y_train, random_state=49, test_size=0.2,
                                                          stratify=y_train)

    # 使用VAE进行数据增强
    X_train, y_train, X_valid, y_valid, vae_time = sampling_with_vae(
        X_train, y_train, X_valid, y_valid, tokenizer, auto_model, device, use_vae=True)

    tokens_train, tokens_val, tokens_test = tokenize_data(X_train, X_valid, X_test)
    Y_train = pd.DataFrame(y_train)
    y_val = pd.DataFrame(y_valid)
    y_test = pd.DataFrame(y_test)

    Y_train.columns = ['which_tests']
    y_val.columns = ['which_tests']
    y_test.columns = ['which_tests']

    train_y = torch.tensor(Y_train['which_tests'].values)
    val_y = torch.tensor(y_val['which_tests'].values)
    test_y = torch.tensor(y_test['which_tests'].values)

    train_seq, train_mask, val_seq, val_mask, test_seq, test_mask = text_to_tensors(tokens_train, tokens_val,
                                                                                    tokens_test)
    train_dataloader, val_dataloader = data_loaders(train_seq, train_mask, train_y, val_seq, val_mask, val_y)

    class_weights = compute_class_weight('balanced', classes=np.unique(Y_train.values), y=np.ravel(Y_train.values))
    weights = torch.tensor(class_weights, dtype=torch.float).to(device)
    cross_entropy = nn.NLLLoss(weight=weights)

    epochs = 20
    print("Class Weights:", class_weights)
    print(f"VAE augmentation time for fold {fold_number}: {vae_time:.2f} seconds")

    model = BERT_Arch(auto_model).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-5)

    gc.collect()
    torch.cuda.empty_cache()

    best_valid_loss = float('inf')
    train_losses = []
    valid_losses = []

    for epoch in range(epochs):
        print(f'\nEpoch {epoch + 1} / {epochs}')
        train_loss = train(model, train_dataloader, optimizer, cross_entropy, device)
        valid_loss = evaluate(model, val_dataloader, cross_entropy, device)

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            # 保存每个fold的checkpoint
            fold_checkpoint_path = os.path.join(checkpoint_dir, f"model_fold_{fold_number}.pt")
            torch.save({
                'fold_number': fold_number,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'valid_loss': valid_loss,
                'vae_augmentation_time': vae_time
            }, fold_checkpoint_path)
            print(f"Checkpoint saved for fold {fold_number}")

        train_losses.append(train_loss)
        valid_losses.append(valid_loss)
        print(f'Training Loss: {train_loss:.3f}')
        print(f'Validation Loss: {valid_loss:.3f}')

    # 加载最佳模型进行测试
    fold_checkpoint_path = os.path.join(checkpoint_dir, f"model_fold_{fold_number}.pt")
    checkpoint = torch.load(fold_checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])

    with torch.no_grad():
        preds = give_test_data_in_chunks(model, X_test, tokenizer, device)

    # 存储预测结果
    all_predictions.extend(preds)
    all_actuals.extend(test_y.numpy())
    all_projects.extend(test_projects)
    all_class_names.extend(test_class_names)
    all_test_names.extend(test_test_names)

    print(classification_report(test_y, preds))
    tn, fp, fn, tp = confusion_matrix(test_y, preds, labels=[0, 1]).ravel()
    TN += tn
    FP += fp
    FN += fn
    TP += tp

    del model
    del auto_model
    torch.cuda.empty_cache()

    fold_end_time = time.time()
    fold_time = fold_end_time - fold_start_time
    fold_times.append(fold_time)
    print(f"Fold {fold_number} completed in {fold_time:.2f} seconds")

    fold_number += 1


# 计算整体指标
def get_evaluation_scores(tn, fp, fn, tp):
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


# 计算AUC
try:
    auc_score = roc_auc_score(all_actuals, all_predictions)
except:
    auc_score = 0

accuracy, F1, Precision, Recall = get_evaluation_scores(TN, FP, FN, TP)

result = pd.DataFrame([{
    'Accuracy': accuracy,
    'F1': F1,
    'Precision': Precision,
    'Recall': Recall,
    'AUC': auc_score,
    'TN': TN,
    'FP': FP,
    'FN': FN,
    'TP': TP
}])
result.to_csv(results_file, index=False)

# 生成第一个额外文件：每个测试的详细信息
test_details_df = pd.DataFrame({
    'project': all_projects,
    'class_name': all_class_names,
    'test_name': all_test_names,
    'Matrix_label': all_actuals,
    'Predicted_label': all_predictions
})
test_details_df.to_csv(detailed_results_file, index=False)
print(f"\nDetailed test results saved to {detailed_results_file}")

# 生成第二个额外文件：每个项目的预测情况
project_summary = []

unique_projects = set(all_projects)
for project in unique_projects:
    project_indices = [i for i, p in enumerate(all_projects) if p == project]
    project_preds = [all_predictions[i] for i in project_indices]
    project_actuals = [all_actuals[i] for i in project_indices]

    tn, fp, fn, tp = confusion_matrix(project_actuals, project_preds, labels=[0, 1]).ravel()

    if tp + fp > 0:
        precision = tp / (tp + fp)
    else:
        precision = 0

    if tp + fn > 0:
        recall = tp / (tp + fn)
    else:
        recall = 0

    if precision + recall > 0:
        f1 = 2 * (precision * recall) / (precision + recall)
    else:
        f1 = 0

    project_summary.append({
        'project': project,
        'TP': tp,
        'FN': fn,
        'FP': fp,
        'TN': tn,
        'Precision': f"{precision * 100:.0f}%",
        'Recall': f"{recall * 100:.0f}%",
        'F1': f"{f1 * 100:.0f}%"
    })

project_summary_df = pd.DataFrame(project_summary)
project_summary_df = project_summary_df.sort_values('project')
project_summary_df.to_csv(project_summary_file, index=False)
print(f"Project prediction summary saved to {project_summary_file}")

total_time = time.time() - execution_time
print(f"\nThe process completed in: {total_time:.5f} seconds")
print(f"Average time per fold: {np.mean(fold_times):.2f} seconds")
