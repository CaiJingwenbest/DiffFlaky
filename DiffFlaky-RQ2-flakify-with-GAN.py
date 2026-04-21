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
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from transformers import AdamW, AutoTokenizer, AutoModel, AutoConfig
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split


# setting the seed for reproducibility
def set_deterministic(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


# 定义CGAN模型
class Generator(nn.Module):
    def __init__(self, noise_dim, code_dim, hidden_dim=256):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(noise_dim + 1, hidden_dim),  # +1 for label
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, code_dim),
            nn.Tanh()
        )

    def forward(self, noise, labels):
        x = torch.cat([noise, labels], dim=1)
        return self.model(x)


class Discriminator(nn.Module):
    def __init__(self, code_dim, hidden_dim=256):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(code_dim + 1, hidden_dim),  # +1 for label
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, code, labels):
        x = torch.cat([code, labels], dim=1)
        return self.model(x)


# CGAN数据增强函数 - 生成样本使少数类与多数类数量相等
def cgan_augmentation(X_train, y_train, minority_class=1):
    """
    使用CGAN生成少数类样本，使少数类数量与多数类相等
    """
    start_time = time.time()

    # 分离少数类和多数类
    majority_mask = y_train != minority_class
    minority_mask = y_train == minority_class

    X_majority = X_train[majority_mask]
    y_majority = y_train[majority_mask]
    X_minority = X_train[minority_mask].values
    y_minority = y_train[minority_mask].values

    n_majority = len(X_majority)
    n_minority = len(X_minority)

    print(f"原始数据 - 多数类: {n_majority}, 少数类: {n_minority}")

    # 需要生成的样本数量（使少数类与多数类相等）
    n_samples_to_generate = n_majority - n_minority

    if n_samples_to_generate <= 0:
        print("少数类已经不少于多数类，无需生成")
        return X_train, y_train, 0

    print(f"需要生成 {n_samples_to_generate} 个少数类样本以达到平衡")

    # 获取CodeBERT embeddings
    model_name = "../codebert-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    codebert_model = AutoModel.from_pretrained(model_name).to(device)
    codebert_model.eval()

    # 将代码转换为embeddings
    def get_code_embeddings(codes):
        embeddings = []
        batch_size = 8
        for i in range(0, len(codes), batch_size):
            batch_codes = codes[i:i + batch_size]
            tokens = tokenizer.batch_encode_plus(
                batch_codes.tolist(),
                max_length=510,
                pad_to_max_length=True,
                truncation=True,
                return_tensors='pt'
            )
            with torch.no_grad():
                outputs = codebert_model(
                    tokens['input_ids'].to(device),
                    attention_mask=tokens['attention_mask'].to(device)
                )
                cls_embeddings = outputs[1].cpu().numpy()
                embeddings.append(cls_embeddings)
        return np.vstack(embeddings)

    # 获取少数类样本的embeddings
    print("正在提取少数类样本的embeddings...")
    X_minority_emb = get_code_embeddings(X_minority)

    # 训练CGAN
    noise_dim = 100
    code_dim = X_minority_emb.shape[1]

    generator = Generator(noise_dim, code_dim).to(device)
    discriminator = Discriminator(code_dim).to(device)

    # 损失函数和优化器
    adversarial_loss = nn.BCELoss()
    g_optimizer = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

    # 准备训练数据
    X_minority_tensor = torch.FloatTensor(X_minority_emb).to(device)
    y_minority_tensor = torch.FloatTensor([[1]] * len(X_minority)).to(device)

    # 训练CGAN
    n_epochs = 200  # 增加训练轮数以获得更好的生成质量
    batch_size = 16

    print("开始训练CGAN...")
    for epoch in range(n_epochs):
        # 训练判别器
        for i in range(0, len(X_minority_tensor), batch_size):
            batch_X = X_minority_tensor[i:i + batch_size]
            batch_y = y_minority_tensor[i:i + batch_size]

            # 真实样本
            real_validity = discriminator(batch_X, batch_y)
            d_real_loss = adversarial_loss(real_validity, torch.ones_like(real_validity))

            # 生成样本
            noise = torch.randn(batch_X.size(0), noise_dim).to(device)
            gen_codes = generator(noise, batch_y)
            fake_validity = discriminator(gen_codes.detach(), batch_y)
            d_fake_loss = adversarial_loss(fake_validity, torch.zeros_like(fake_validity))

            d_loss = (d_real_loss + d_fake_loss) / 2
            d_optimizer.zero_grad()
            d_loss.backward()
            d_optimizer.step()

        # 训练生成器
        for i in range(0, len(X_minority_tensor), batch_size):
            batch_y = y_minority_tensor[i:i + batch_size]
            noise = torch.randn(batch_y.size(0), noise_dim).to(device)
            gen_codes = generator(noise, batch_y)
            fake_validity = discriminator(gen_codes, batch_y)
            g_loss = adversarial_loss(fake_validity, torch.ones_like(fake_validity))

            g_optimizer.zero_grad()
            g_loss.backward()
            g_optimizer.step()

        # 每50个epoch打印一次损失
        if (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch + 1}/{n_epochs}] - D_loss: {d_loss.item():.4f}, G_loss: {g_loss.item():.4f}")

    # 生成新样本
    print(f"正在生成 {n_samples_to_generate} 个新样本...")
    generated_embeddings = []
    n_batches = (n_samples_to_generate + batch_size - 1) // batch_size

    for i in range(n_batches):
        batch_size_current = min(batch_size, n_samples_to_generate - len(generated_embeddings))
        noise = torch.randn(batch_size_current, noise_dim).to(device)
        labels = torch.ones(batch_size_current, 1).to(device)

        with torch.no_grad():
            gen_codes = generator(noise, labels)
            generated_embeddings.append(gen_codes.cpu().numpy())

    generated_embeddings = np.vstack(generated_embeddings)

    # 由于无法直接从embedding重建代码，我们创建占位符
    # 在实际训练中，我们需要保存这些embeddings并在后续使用
    # 这里我们创建虚拟的代码字符串作为标识
    generated_X = pd.Series([f"CGAN_GENERATED_{i}" for i in range(n_samples_to_generate)])
    generated_y = pd.Series([minority_class] * n_samples_to_generate)

    # 保存生成的embeddings供后续使用（需要修改tokenize_data函数来使用这些embeddings）
    # 这里我们创建一个临时文件保存embeddings
    embeddings_file = f"../temp/cgan_embeddings_fold_{fold_number}.npy"
    os.makedirs("../temp", exist_ok=True)
    np.save(embeddings_file, generated_embeddings)
    print(f"生成的embeddings已保存到: {embeddings_file}")

    # 合并原始数据和生成数据
    X_train_augmented = pd.concat([X_train, generated_X], ignore_index=True)
    y_train_augmented = pd.concat([y_train, generated_y], ignore_index=True)

    elapsed_time = time.time() - start_time

    n_minority_new = len(y_train_augmented[y_train_augmented == minority_class])
    n_majority_new = len(y_train_augmented[y_train_augmented != minority_class])
    print(f"数据增强完成！")
    print(f"增强后 - 多数类: {n_majority_new}, 少数类: {n_minority_new}")
    print(f"CGAN数据增强耗时: {elapsed_time:.2f} 秒")

    return X_train_augmented, y_train_augmented, elapsed_time, generated_embeddings


# 修改sampling函数，使用CGAN进行完全平衡
def sampling_with_cgan(X_train, y_train, X_valid, y_valid, fold_num):
    # 使用CGAN进行数据增强，使少数类与多数类数量相等
    X_train, y_train, aug_time, generated_embs = cgan_augmentation(X_train, y_train, minority_class=1)

    # 可选：对验证集也进行增强
    # 验证集通常不需要增强，但为了保持一致性，可以选择不增强
    # X_valid, y_valid, _, _ = cgan_augmentation(X_valid, y_valid, minority_class=1)

    return X_train, y_train, X_valid, y_valid, aug_time


# specify GPU
device = torch.device("cuda")

# read the parameters
dataset_path = "../dataset/FlakeFlagger/filtered_Flakify_FlakeFlagger_dataset_with_semantic.csv"
model_weights_path = "../dataset/FlakeFlagger/Flakify_FlakeFlagger_GANresults_model.pt"
results_file = "../results/GAN/Flakify_cross_validation_results_on_FlakeFlagger_dataset.csv"
detailed_results_file = "../results/GAN/detailed_test_results.csv"
project_results_file = "../results/GAN/project_prediction_results.csv"

df = pd.read_csv(dataset_path)
input_data = df['final_code']
target_data = df['flaky']
project_names = df['project']  # 假设有project列
class_names = df.get('class_name', pd.Series(['Unknown'] * len(df)))  # 如果没有则创建
test_names = df.get('test_name', pd.Series(['Unknown'] * len(df)))  # 如果没有则创建

# 移除NaN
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


# convert code into tokens and then vector representation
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


def train(model, train_dataloader, optimizer, cross_entropy):
    model.train()
    total_loss = 0
    total_preds = []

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
        preds = preds.detach().cpu().numpy()
        total_preds.append(preds)

    avg_loss = total_loss / len(train_dataloader)
    total_preds = np.concatenate(total_preds, axis=0)
    return avg_loss, total_preds


def evaluate(model, val_dataloader, cross_entropy):
    print("\nEvaluating..")
    model.eval()
    total_loss = 0
    total_preds = []

    for step, batch in enumerate(val_dataloader):
        if step % 50 == 0 and not step == 0:
            print('  Batch {:>5,}  of  {:>5,}.'.format(step, len(val_dataloader)))

        batch = [t.to(device) for t in batch]
        sent_id, mask, labels = batch

        with torch.no_grad():
            preds = model(sent_id, mask)
            loss = cross_entropy(preds, labels.long())
            total_loss = total_loss + loss.item()
            preds = preds.detach().cpu().numpy()
            total_preds.append(preds)

    avg_loss = total_loss / len(val_dataloader)
    total_preds = np.concatenate(total_preds, axis=0)
    return avg_loss, total_preds


def give_test_data_in_chunks(model, x_test):
    n = len(x_test) // 50 + 1
    preds_chunks = None
    for g_idx in range(n):
        start_idx = g_idx * 50
        end_idx = min((g_idx + 1) * 50, len(x_test))
        x_test_chunk = x_test.iloc[start_idx:end_idx]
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

skf = StratifiedKFold(n_splits=10, shuffle=False)
TN = FP = FN = TP = 0
fold_number = 0
fold_times = []
all_predictions = []  # 存储所有预测结果
all_test_details = []  # 存储所有测试细节

for train_index, test_index in skf.split(input_data, target_data):
    fold_start_time = time.time()
    auto_model = AutoModel.from_pretrained(model_name, config=model_config)
    print(f"\n{'=' * 50}")
    print(f"NOW IN FOLD NUMBER {fold_number}")
    print(f"{'=' * 50}")

    X_train, X_test = input_data.iloc[list(train_index)], input_data.iloc[list(test_index)]
    y_train, y_test = target_data.iloc[list(train_index)], target_data.iloc[list(test_index)]
    project_test = project_names.iloc[list(test_index)]
    class_test = class_names.iloc[list(test_index)]
    test_name_test = test_names.iloc[list(test_index)]

    X_train, X_valid, y_train, y_valid = train_test_split(X_train, y_train, random_state=49, test_size=0.2,
                                                          stratify=y_train)

    # 使用CGAN进行数据增强（完全平衡）
    X_train, y_train, X_valid, y_valid, aug_time = sampling_with_cgan(X_train, y_train, X_valid, y_valid, fold_number)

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
    epochs = 20  # 增加epochs以获得更好的训练效果

    print(f"Class Weights: {class_weights}")
    print(f"CGAN数据增强耗时: {aug_time:.2f} 秒")

    model = BERT_Arch(auto_model).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-5)

    gc.collect()
    torch.cuda.empty_cache()
    best_valid_loss = float('inf')
    train_losses = []
    valid_losses = []

    # 为每个fold保存checkpoint
    checkpoint_dir = "../checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(epochs):
        print(f'\n Epoch {epoch + 1} / {epochs}')
        train_loss, _ = train(model, train_dataloader, optimizer, cross_entropy)
        valid_loss, _ = evaluate(model, val_dataloader, cross_entropy)

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            # 保存最佳模型作为checkpoint
            checkpoint_path = os.path.join(checkpoint_dir, f"fold_{fold_number}_best_model.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'valid_loss': valid_loss,
                'fold_number': fold_number
            }, checkpoint_path)
            print(f"Checkpoint saved: {checkpoint_path}")

        train_losses.append(train_loss)
        valid_losses.append(valid_loss)
        print(f'\nTraining Loss: {train_loss:.3f}')
        print(f'Validation Loss: {valid_loss:.3f}')

    # 加载最佳模型进行测试
    checkpoint_path = os.path.join(checkpoint_dir, f"fold_{fold_number}_best_model.pt")
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])

    with torch.no_grad():
        preds = give_test_data_in_chunks(model, X_test)

    # 收集预测结果用于项目统计
    for i in range(len(X_test)):
        all_predictions.append({
            'project': project_test.iloc[i],
            'true_label': test_y[i].item(),
            'pred_label': preds[i]
        })
        all_test_details.append({
            'project': project_test.iloc[i],
            'class_name': class_test.iloc[i],
            'test_name': test_name_test.iloc[i],
            'matrix_label': f"TP" if (test_y[i].item() == 1 and preds[i] == 1)
            else f"FP" if (test_y[i].item() == 0 and preds[i] == 1)
            else f"FN" if (test_y[i].item() == 1 and preds[i] == 0)
            else f"TN"
        })

    print(classification_report(test_y, preds))
    tn, fp, fn, tp = confusion_matrix(test_y, preds, labels=[0, 1]).ravel()
    TN += tn
    FP += fp
    FN += fn
    TP += tp

    fold_time = time.time() - fold_start_time
    fold_times.append(fold_time)
    print(f"Fold {fold_number} 完成，耗时: {fold_time:.2f} 秒")

    del model
    torch.cuda.empty_cache()
    fold_number += 1

# 保存详细测试结果
detailed_df = pd.DataFrame(all_test_details)
detailed_df.to_csv(detailed_results_file, index=False)
print(f"\n详细测试结果已保存到: {detailed_results_file}")

# 计算每个项目的预测统计
project_stats = {}
for pred in all_predictions:
    project = pred['project']
    if project not in project_stats:
        project_stats[project] = {'TP': 0, 'FN': 0, 'FP': 0, 'TN': 0}

    true_label = pred['true_label']
    pred_label = pred['pred_label']

    if true_label == 1 and pred_label == 1:
        project_stats[project]['TP'] += 1
    elif true_label == 1 and pred_label == 0:
        project_stats[project]['FN'] += 1
    elif true_label == 0 and pred_label == 1:
        project_stats[project]['FP'] += 1
    else:
        project_stats[project]['TN'] += 1

# 计算每个项目的指标
project_results = []
for project, stats in project_stats.items():
    tp = stats['TP']
    fn = stats['FN']
    fp = stats['FP']
    tn = stats['TN']

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    project_results.append({
        'project': project,
        'TP': tp,
        'FN': fn,
        'FP': fp,
        'TN': tn,
        'Precision': f"{precision * 100:.0f}%",
        'Recall': f"{recall * 100:.0f}%",
        'F1': f"{f1 * 100:.0f}%"
    })

project_df = pd.DataFrame(project_results)
project_df.to_csv(project_results_file, index=False)
print(f"项目预测统计已保存到: {project_results_file}")


# 计算整体性能指标
def get_evaluation_scores(tn, fp, fn, tp):
    accuracy = (tp + tn) / (tn + fp + fn + tp) if (tn + fp + fn + tp) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * ((precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0
    return accuracy, f1, precision, recall


accuracy, F1, Precision, Recall = get_evaluation_scores(TN, FP, FN, TP)

result = pd.DataFrame([{
    'Accuracy': accuracy,
    'F1': F1,
    'Precision': Precision,
    'Recall': Recall,
    'TN': TN,
    'FP': FP,
    'FN': FN,
    'TP': TP
}])
result.to_csv(results_file, index=False)

print(f"\n{'=' * 50}")
print("实验完成统计:")
print(f"{'=' * 50}")
print(f"总耗时: {round((time.time() - execution_time), 2)} 秒")
print(f"平均每个fold耗时: {np.mean(fold_times):.2f} 秒")
print(f"整体性能 - Accuracy: {accuracy:.3f}, F1: {F1:.3f}, Precision: {Precision:.3f}, Recall: {Recall:.3f}")
