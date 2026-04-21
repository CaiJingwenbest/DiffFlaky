import os
import random
import time
import sys
import gc
os.environ["TOKENIZERS_PARALLELISM"] = "false"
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
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split


# setting the seed for reproducibility
def set_deterministic(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


# specify GPU
device = torch.device("cuda")

# read the parameters

# dataset_path = sys.argv[1]
# model_weights_path = sys.argv[2]
# results_file = sys.argv[3]

dataset_path = "../dataset/FlakeFlagger/filtered_Flakify_FlakeFlagger_dataset_with_semantic.csv"
model_weights_path = "../dataset/FlakeFlagger/Flakify_FlakeFlagger_model.pt"
results_file = "../results/smote/Flakify_cross_validation_results_on_FlakeFlagger_dataset.csv"

# 新增结果文件路径
detailed_results_file = "../results/smote/detailed_test_results.csv"
project_summary_file = "../results/smote/project_prediction_summary.csv"


df = pd.read_csv(dataset_path)
input_data = df[
    'final_code']  # use the 'full_code' column to run Flakify using the full code instead of pre-processed code
target_data = df['flaky']

# 获取project, class_name, test_name列（如果存在）
project_column = df['project'] if 'project' in df.columns else None
class_name_column = df['class_name'] if 'class_name' in df.columns else None
test_name_column = df['test_name'] if 'test_name' in df.columns else None

df.head()
# 找出 input_data 和 target_data 中存在 NaN 的下标（取并集）
nan_indices = input_data[input_data.isna()].index.union(target_data[target_data.isna()].index)

# 移除包含 NaN 的行
input_data = input_data.drop(nan_indices)
target_data = target_data.drop(nan_indices)
if project_column is not None:
    project_column = project_column.drop(nan_indices)
if class_name_column is not None:
    class_name_column = class_name_column.drop(nan_indices)
if test_name_column is not None:
    test_name_column = test_name_column.drop(nan_indices)


# 使用CodeBERT将文本转换为向量表示
def get_code_embeddings(text_series, tokenizer, model):
    """将代码文本转换为CodeBERT的向量表示"""
    embeddings_list = []
    batch_size = 8

    for i in range(0, len(text_series), batch_size):
        batch_texts = text_series.iloc[i:i + batch_size].tolist()

        # Tokenize
        tokens = tokenizer.batch_encode_plus(
            batch_texts,
            max_length=510,
            pad_to_max_length=True,
            truncation=True,
            return_tensors='pt'
        )

        # Move to device
        input_ids = tokens['input_ids'].to(device)
        attention_mask = tokens['attention_mask'].to(device)

        # Get embeddings
        with torch.no_grad():
            outputs = model(input_ids, attention_mask=attention_mask)
            # 使用[CLS] token的表示
            cls_embeddings = outputs[1]  # pooler output

        embeddings_list.append(cls_embeddings.cpu().numpy())

        # 清理内存
        del tokens, input_ids, attention_mask, outputs
        torch.cuda.empty_cache()

    # 合并所有embeddings
    all_embeddings = np.vstack(embeddings_list)
    return all_embeddings


# 使用SMOTE进行数据增强（在向量空间）
def sampling_with_smote_embedding(X_train_embeddings, y_train, X_valid_embeddings, y_valid):
    start_time = time.time()

    # 初始化SMOTE，将少数类增强到与多数类相同数量
    smote = SMOTE(sampling_strategy='auto', random_state=49)

    # 应用SMOTE到训练集的embeddings上
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_embeddings, y_train)

    # 对于验证集，只进行过采样（如果需要的话）
    smote_valid = SMOTE(sampling_strategy='auto', random_state=49)
    X_valid_resampled, y_valid_resampled = smote_valid.fit_resample(X_valid_embeddings, y_valid)

    end_time = time.time()
    smote_time = end_time - start_time

    # 打印增强前后的类别分布
    unique_train, counts_train = np.unique(y_train_resampled, return_counts=True)
    unique_valid, counts_valid = np.unique(y_valid_resampled, return_counts=True)

    print(f"SMOTE数据增强耗时: {smote_time:.2f}秒")


    return X_train_resampled, y_train_resampled, X_valid_resampled, y_valid_resampled, smote_time


# define CodeBERT model
model_name = "../codebert-base"
# model_name = "microsoft/codebert-base"
model_config = AutoConfig.from_pretrained(model_name, return_dict=False, output_hidden_states=True)
tokenizer = AutoTokenizer.from_pretrained(model_name)
auto_model = AutoModel.from_pretrained(model_name, config=model_config)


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


# convert vector representation to tensors
def text_to_tensors(tokens_train, tokens_val, tokens_test):
    train_seq = torch.tensor(tokens_train['input_ids'])
    train_mask = torch.tensor(tokens_train['attention_mask'])

    val_seq = torch.tensor(tokens_val['input_ids'])
    val_mask = torch.tensor(tokens_val['attention_mask'])

    test_seq = torch.tensor(tokens_test['input_ids'])
    test_mask = torch.tensor(tokens_test['attention_mask'])

    return train_seq, train_mask, val_seq, val_mask, test_seq, test_mask


# sett seed for data_loaders for output reproducibility
def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    numpy.random.seed(worker_seed)
    random.seed(worker_seed)


g = torch.Generator()
seed = 42  # any number
set_deterministic(seed)


def data_loaders_from_embeddings(train_embeddings, train_y, val_embeddings, val_y):
    """从embeddings创建数据加载器"""
    batch_size = 2

    # 转换为tensors
    train_embeddings_tensor = torch.tensor(train_embeddings, dtype=torch.float32)
    train_y_tensor = torch.tensor(train_y, dtype=torch.long)
    val_embeddings_tensor = torch.tensor(val_embeddings, dtype=torch.float32)
    val_y_tensor = torch.tensor(val_y, dtype=torch.long)

    # wrap tensors
    train_data = TensorDataset(train_embeddings_tensor, train_y_tensor)
    train_sampler = RandomSampler(train_data)
    train_dataloader = DataLoader(
        train_data, sampler=train_sampler, batch_size=batch_size, worker_init_fn=seed_worker)

    val_data = TensorDataset(val_embeddings_tensor, val_y_tensor)
    val_sampler = SequentialSampler(val_data)
    val_dataloader = DataLoader(val_data, sampler=val_sampler, batch_size=batch_size, worker_init_fn=seed_worker)

    return train_dataloader, val_dataloader


# set up the neural network for fine-tuning on embeddings
class BERT_Arch_On_Embeddings(nn.Module):
    """直接使用预计算的embeddings的神经网络"""

    def __init__(self, input_dim=768):
        super(BERT_Arch_On_Embeddings, self).__init__()

        # dropout layer
        self.dropout = nn.Dropout(0.1)

        # relu activation function
        self.relu = nn.ReLU()

        # dense layer 1
        self.fc1 = nn.Linear(input_dim, 512)

        # dense layer 2 (Output layer)
        self.fc2 = nn.Linear(512, 2)

        # softmax activation function
        self.softmax = nn.LogSoftmax(dim=-1)

    # define the forward pass
    def forward(self, embeddings):
        fc1_output = self.fc1(embeddings)
        relu_output = self.relu(fc1_output)
        dropout_output = self.dropout(relu_output)
        fc2_output = self.fc2(dropout_output)
        final_output = self.softmax(fc2_output)
        return final_output


# train the model
def train_embeddings():
    model.train()
    total_loss = 0

    for step, batch in enumerate(train_dataloader):
        if step % 50 == 0 and not step == 0:
            print('  Batch {:>5,}  of  {:>5,}.'.format(step, len(train_dataloader)))

        # push the batch to gpu
        embeddings, labels = batch
        embeddings = embeddings.to(device)
        labels = labels.to(device)

        # clear previously calculated gradients
        model.zero_grad()

        # get model predictions for the current batch
        preds = model(embeddings)

        # compute the loss between actual and predicted values
        loss = cross_entropy(preds, labels)

        # add on to the total loss
        total_loss = total_loss + loss.item()

        # backward pass to calculate the gradients
        loss.backward()

        # clip the the gradients to 1.0
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        # update parameters
        optimizer.step()

    # compute the training loss of the epoch
    avg_loss = total_loss / len(train_dataloader)
    return avg_loss, None


# evaluate the model
def evaluate_embeddings():
    print("\nEvaluating..")
    model.eval()
    total_loss = 0
    total_preds = []

    for step, batch in enumerate(val_dataloader):
        if step % 50 == 0 and not step == 0:
            print('  Batch {:>5,}  of  {:>5,}.'.format(step, len(val_dataloader)))

        # push the batch to gpu
        embeddings, labels = batch
        embeddings = embeddings.to(device)
        labels = labels.to(device)

        # deactivate autograd
        with torch.no_grad():
            # model predictions
            preds = model(embeddings)

            # compute the validation loss
            loss = cross_entropy(preds, labels)
            total_loss = total_loss + loss.item()

            preds = preds.detach().cpu().numpy()
            total_preds.append(preds)

    avg_loss = total_loss / len(val_dataloader)
    total_preds = np.concatenate(total_preds, axis=0)
    return avg_loss, total_preds


def get_evaluation_scores(tn, fp, fn, tp):
    print("get_score method is defined")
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


# give test data to the model
def predict_test_embeddings(test_embeddings):
    """在测试embeddings上进行预测"""
    model.eval()
    test_embeddings_tensor = torch.tensor(test_embeddings, dtype=torch.float32)

    # 分批处理避免内存溢出
    batch_size = 8
    all_preds = []
    all_probas = []

    with torch.no_grad():
        for i in range(0, len(test_embeddings_tensor), batch_size):
            batch = test_embeddings_tensor[i:i + batch_size].to(device)
            preds = model(batch)
            preds_np = preds.cpu().numpy()
            all_preds.append(preds_np)
            all_probas.append(np.exp(preds_np[:, 1]))

    preds_concat = np.concatenate(all_preds, axis=0)
    preds_labels = np.argmax(preds_concat, axis=1)
    probas = np.concatenate(all_probas, axis=0)

    return preds_labels, probas


execution_time = time.time()
print("Start time of the experiment", execution_time)
skf = StratifiedKFold(n_splits=10, shuffle=False)
TN = FP = FN = TP = 0
fold_number = 0

# 创建列表来存储每个fold的运行时间
fold_times = []
all_detailed_results = []  # 存储详细测试结果
project_predictions = {}  # 存储每个项目的预测统计

# 创建checkpoint目录
checkpoint_dir = "../checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)

for train_index, test_index in skf.split(input_data, target_data):
    # 记录当前fold开始时间
    fold_start_time = time.time()

    print(" NOW IN FOLD NUMBER", fold_number)
    X_train, X_test = input_data.iloc[list(train_index)], input_data.iloc[list(test_index)]
    y_train, y_test = target_data.iloc[list(train_index)], target_data.iloc[list(test_index)]

    if project_column is not None:
        X_test_project = project_column.iloc[list(test_index)]
    if class_name_column is not None:
        X_test_class = class_name_column.iloc[list(test_index)]
    if test_name_column is not None:
        X_test_testname = test_name_column.iloc[list(test_index)]

    X_train_text, X_valid_text, y_train, y_valid = train_test_split(
        X_train, y_train, random_state=49, test_size=0.2, stratify=y_train
    )

    X_train_embeddings = get_code_embeddings(X_train_text, tokenizer, auto_model.to(device))
    X_valid_embeddings = get_code_embeddings(X_valid_text, tokenizer, auto_model)
    X_test_embeddings = get_code_embeddings(X_test, tokenizer, auto_model)

    # 使用SMOTE进行数据增强
    X_train_resampled, y_train_resampled, X_valid_resampled, y_valid_resampled, smote_time = sampling_with_smote_embedding(
        X_train_embeddings, y_train.values, X_valid_embeddings, y_valid.values
    )

    # 创建数据加载器
    train_dataloader, val_dataloader = data_loaders_from_embeddings(
        X_train_resampled, y_train_resampled, X_valid_resampled, y_valid_resampled
    )

    # compute the class weights
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train_resampled), y=y_train_resampled)
    weights = torch.tensor(class_weights, dtype=torch.float).to(device)

    # define the loss function
    cross_entropy = nn.NLLLoss(weight=weights)

    # number of training epochs
    epochs = 20

    print("Class Weights:", class_weights)

    # 创建模型
    model = BERT_Arch_On_Embeddings(input_dim=768)
    model = model.to(device)

    # define the optimizer
    optimizer = AdamW(model.parameters(), lr=1e-5)

    gc.collect()
    torch.cuda.empty_cache()

    # set initial loss to infinite
    best_valid_loss = float('inf')

    # empty lists to store training and validation loss
    train_losses = []
    valid_losses = []

    # for each epoch
    for epoch in range(epochs):
        print('\n Epoch {:} / {:}'.format(epoch + 1, epochs))

        # train the model
        train_loss, _ = train_embeddings()

        # evaluate the model
        valid_loss, _ = evaluate_embeddings()

        # save the best model
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            # 为每个fold保存checkpoint
            fold_checkpoint_path = os.path.join(checkpoint_dir, f"model_fold_{fold_number}.pt")
            torch.save({
                'fold': fold_number,
                'model_state_dict': model.state_dict(),
                'best_valid_loss': best_valid_loss,
                'fold_start_time': fold_start_time,
                'smote_time': smote_time
            }, fold_checkpoint_path)
            print(f"Checkpoint saved for fold {fold_number} at {fold_checkpoint_path}")

        train_losses.append(train_loss)
        valid_losses.append(valid_loss)

        print(f'\nTraining Loss: {train_loss:.3f}')
        print(f'Validation Loss: {valid_loss:.3f}')

    # 加载最佳模型
    checkpoint = torch.load(fold_checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])

    # 预测测试集
    preds, probas = predict_test_embeddings(X_test_embeddings)

    # 收集详细测试结果
    for idx in range(len(X_test)):
        result_dict = {
            'fold': fold_number,
            'Matrix_label': int(preds[idx])
        }
        if project_column is not None:
            result_dict['project'] = X_test_project.iloc[idx]
        if class_name_column is not None:
            result_dict['class_name'] = X_test_class.iloc[idx]
        if test_name_column is not None:
            result_dict['test_name'] = X_test_testname.iloc[idx]
        all_detailed_results.append(result_dict)

        # 收集项目级别的预测统计
        if project_column is not None:
            project_name = X_test_project.iloc[idx]
            if project_name not in project_predictions:
                project_predictions[project_name] = {'TP': 0, 'FN': 0, 'FP': 0, 'TN': 0}

            true_label = y_test.iloc[idx]
            pred_label = preds[idx]

            if true_label == 1 and pred_label == 1:
                project_predictions[project_name]['TP'] += 1
            elif true_label == 1 and pred_label == 0:
                project_predictions[project_name]['FN'] += 1
            elif true_label == 0 and pred_label == 1:
                project_predictions[project_name]['FP'] += 1
            elif true_label == 0 and pred_label == 0:
                project_predictions[project_name]['TN'] += 1

    print(classification_report(y_test, preds))

    # 计算AUC
    try:
        auc_score = roc_auc_score(y_test, probas)
        print(f"AUC Score: {auc_score:.3f}")
    except:
        auc_score = 0.5

    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
    TN = TN + tn
    FP = FP + fp
    FN = FN + fn
    TP = TP + tp

    del model
    torch.cuda.empty_cache()

    fold_number = fold_number + 1

# 保存详细测试结果
detailed_results_df = pd.DataFrame(all_detailed_results)
detailed_results_df.to_csv(detailed_results_file, index=False)
print(f"详细测试结果已保存到: {detailed_results_file}")

# 生成项目预测汇总表
if project_column is not None:
    project_summary = []
    for project_name, metrics in project_predictions.items():
        tp = metrics['TP']
        fn = metrics['FN']
        fp = metrics['FP']
        tn = metrics['TN']

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        project_summary.append({
            'project': project_name,
            'TP': tp,
            'FN': fn,
            'FP': fp,
            'TN': tn,
            'Precision': f"{precision:.2%}",
            'Recall': f"{recall:.2%}",
            'F1': f"{f1:.0%}"
        })

    project_summary_df = pd.DataFrame(project_summary)
    project_summary_df.to_csv(project_summary_file, index=False)
    print(f"项目预测汇总已保存到: {project_summary_file}")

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

print("The processed is completed in : (%s) seconds. " % round((time.time() - execution_time), 5))
