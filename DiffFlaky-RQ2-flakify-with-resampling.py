import os
import random
import time
import sys
import gc
import pickle  # 添加用于保存checkpoint

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import numpy
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from PIL.ImageOps import mirror
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from transformers import AdamW, AutoTokenizer, AutoModel, AutoConfig
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score  # 添加roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import RandomOverSampler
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

dataset_path = "../dataset/FlakeFlagger/Flakify_FlakeFlagger_dataset.csv"
model_weights_path = "../dataset/FlakeFlagger/Flakify_FlakeFlagger_model.pt"
results_file = "../results/resampling/Flakify_cross_validation_results_on_FlakeFlagger_dataset.csv"
checkpoint_file = "../results/resampling/cross_validation_checkpoint.pkl"

df = pd.read_csv(dataset_path)
input_data = df['final_code']
target_data = df['flaky']

# 检查并确保存在需要的列
if 'class_name' not in df.columns:
    print("Warning: 'class_name' column not found in dataset, creating empty column")
    df['class_name'] = ''
if 'project' not in df.columns:
    print("Warning: 'project' column not found in dataset, creating empty column")
    df['project'] = ''

df.head()
nan_indices = input_data[input_data.isna()].index.union(target_data[target_data.isna()].index)

input_data = input_data.drop(nan_indices)
target_data = target_data.drop(nan_indices)

if 'test_name' not in df.columns:
    df['test_name'] = df.index.astype(str)
df = df.drop(nan_indices)


# balance dataset
def sampling(X_train, y_train, X_valid, y_valid):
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


def data_loaders(train_seq, train_mask, train_y, val_seq, val_mask, val_y):
    # define a batch size
    batch_size = 2

    # wrap tensors
    train_data = TensorDataset(train_seq, train_mask, train_y)

    # sampler for sampling the data during training
    train_sampler = RandomSampler(train_data)

    # dataLoader for train set
    train_dataloader = DataLoader(
        train_data, sampler=train_sampler, batch_size=batch_size, worker_init_fn=seed_worker)

    # wrap tensors
    val_data = TensorDataset(val_seq, val_mask, val_y)

    # sampler for sampling the data during training
    val_sampler = SequentialSampler(val_data)

    # dataLoader for validation set
    val_dataloader = DataLoader(val_data, sampler=val_sampler, batch_size=batch_size, worker_init_fn=seed_worker)

    return train_dataloader, val_dataloader


# set up the neural network for CodeBERT fine-tuning
class BERT_Arch(nn.Module):

    def __init__(self, bert):
        super(BERT_Arch, self).__init__()

        self.bert = auto_model

        # dropout layer
        self.dropout = nn.Dropout(0.1)

        # relu activation function
        self.relu = nn.ReLU()

        # dense layer 1
        self.fc1 = nn.Linear(768, 512)

        # dense layer 2 (Output layer)
        self.fc2 = nn.Linear(512, 2)

        # softmax activation function
        self.softmax = nn.LogSoftmax(dim=-1)

    # define the forward pass
    def forward(self, sent_id, mask):
        # pass the inputs to the model
        cls_hs = self.bert(sent_id, attention_mask=mask)[1]

        fc1_output = self.fc1(cls_hs)

        relu_output = self.relu(fc1_output)

        dropout_output = self.dropout(relu_output)

        # output layer
        fc2_output = self.fc2(dropout_output)

        # apply softmax activation
        final_output = self.softmax(fc2_output)

        return final_output


# train the model
def train():
    model.train()

    total_loss, total_accuracy = 0, 0

    # empty list to save model predictions
    total_preds = []

    # iterate over batches
    for step, batch in enumerate(train_dataloader):

        # progress update after every 50 batches.
        if step % 50 == 0 and not step == 0:
            print('  Batch {:>5,}  of  {:>5,}.'.format(step, len(train_dataloader)))

        # push the batch to gpu
        batch = [r.to(device) for r in batch]

        sent_id, mask, labels = batch

        # clear previously calculated gradients
        model.zero_grad()

        # get model predictions for the current batch
        preds = model(sent_id, mask)

        # compute the loss between actual and predicted values
        loss = cross_entropy(preds, labels.long())

        # add on to the total loss
        total_loss = total_loss + loss.item()

        # backward pass to calculate the gradients
        loss.backward()

        # clip the the gradients to 1.0. It helps in preventing the exploding gradient problem
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        # update parameters
        optimizer.step()

        # model predictions are stored on GPU. So, push it to CPU
        preds = preds.detach().cpu().numpy()

        # append the model predictions
        total_preds.append(preds)

    # compute the training loss of the epoch
    avg_loss = total_loss / len(train_dataloader)

    # reshape the predictions in form of (number of samples, no. of classes)
    total_preds = np.concatenate(total_preds, axis=0)

    # returns the loss and predictions
    return avg_loss, total_preds


# evaluate the model
def evaluate():
    print("\nEvaluating..")

    # deactivate dropout layers
    model.eval()

    total_loss, total_accuracy = 0, 0

    # empty list to save the model predictions
    total_preds = []

    # iterate over batches
    for step, batch in enumerate(val_dataloader):

        # Progress update every 50 batches.
        if step % 50 == 0 and not step == 0:
            # Calculate elapsed time in minutes.
            # elapsed = format_time(time.time() - t0)

            # Report progress.
            print('  Batch {:>5,}  of  {:>5,}.'.format(
                step, len(val_dataloader)))

        # push the batch to gpu
        batch = [t.to(device) for t in batch]

        sent_id, mask, labels = batch

        # deactivate autograd
        with torch.no_grad():

            # model predictions
            preds = model(sent_id, mask)

            # compute the validation loss between actual and predicted values
            loss = cross_entropy(preds, labels.long())

            total_loss = total_loss + loss.item()

            preds = preds.detach().cpu().numpy()

            total_preds.append(preds)

    # compute the validation loss of the epoch
    avg_loss = total_loss / len(val_dataloader)

    # reshape the predictions in form of (number of samples, no. of classes)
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


# 修改后的函数，支持返回预测概率用于AUC计算
def get_evaluation_scores_with_probs(y_true, y_pred, y_pred_proba):
    """计算包括AUC在内的评估指标"""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    accuracy = (tp + tn) / (tn + fp + fn + tp) if (tn + fp + fn + tp) > 0 else 0
    Precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    Recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    F1 = 2 * ((Precision * Recall) / (Precision + Recall)) if (Precision + Recall) > 0 else 0

    # 计算AUC
    try:
        auc = roc_auc_score(y_true, y_pred_proba[:, 1])  # 使用正类的概率
    except:
        auc = 0  # 如果只有一个类别，AUC无法计算

    return accuracy, F1, Precision, Recall, auc, tn, fp, fn, tp


# give test data to the model in chunks to avoid Cuda out of memory error
def give_test_data_in_chunks(x_test):
    n = len(x_test) / 50
    preds_chunks = None
    preds_proba_chunks = None  # 添加存储概率的变量
    for g, x_test_chunk in x_test.groupby(np.arange(len(x_test)) // n):
        tokens_test = tokenizer.batch_encode_plus(
            x_test_chunk.tolist(), max_length=500, pad_to_max_length=True, truncation=True)
        test_seq = torch.tensor(tokens_test['input_ids'])
        test_mask = torch.tensor(tokens_test['attention_mask'])
        preds_chunk = model(test_seq.to(device), test_mask.to(device))
        preds_chunk_proba = torch.exp(preds_chunk).cpu().numpy()  # 将logits转换为概率
        preds_chunk = preds_chunk.detach().cpu().numpy()

        preds_chunks = preds_chunk if preds_chunks is None else np.append(
            preds_chunks, preds_chunk, axis=0)
        preds_proba_chunks = preds_chunk_proba if preds_proba_chunks is None else np.append(
            preds_proba_chunks, preds_chunk_proba, axis=0)

        preds = np.argmax(preds_chunks, axis=1)

    return preds, preds_proba_chunks


# 保存checkpoint的函数
def save_checkpoint(fold_number, TN, FP, FN, TP, fold_results, all_predictions=None):
    checkpoint_data = {
        'fold_number': fold_number,
        'TN': TN,
        'FP': FP,
        'FN': FN,
        'TP': TP,
        'fold_results': fold_results,  # 存储每个fold的详细结果
        'all_predictions': all_predictions,  # 存储已保存的预测结果
        'timestamp': time.time()
    }
    with open(checkpoint_file, 'wb') as f:
        pickle.dump(checkpoint_data, f)
    print(f"Checkpoint saved at fold {fold_number}")


# 加载checkpoint的函数
def load_checkpoint():
    if os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, 'rb') as f:
                checkpoint_data = pickle.load(f)
            print(f"Found checkpoint at fold {checkpoint_data['fold_number']}")
            return checkpoint_data
        except:
            print("Failed to load checkpoint, starting from beginning")
            return None
    return None


execution_time = time.time()
print("Start time of the experiment", execution_time)
skf = StratifiedKFold(n_splits=10, shuffle=False)

# 尝试加载checkpoint
checkpoint = load_checkpoint()
if checkpoint:
    start_fold = checkpoint['fold_number']
    TN = checkpoint['TN']
    FP = checkpoint['FP']
    FN = checkpoint['FN']
    TP = checkpoint['TP']
    fold_results = checkpoint['fold_results']
    all_predictions = checkpoint.get('all_predictions', [])  # 加载已保存的预测结果
    print(f"Resuming from fold {start_fold}")
else:
    start_fold = 0
    TN = FP = FN = TP = 0
    fold_results = []  # 存储每个fold的结果
    all_predictions = []  # 存储所有fold的预测结果

fold_number = start_fold

# 创建列表来存储每个fold的运行时间
fold_times = []

# 修改循环，从checkpoint的fold开始
for train_index, test_index in list(skf.split(input_data, target_data))[start_fold:]:
    # 记录当前fold开始时间
    fold_start_time = time.time()

    auto_model = AutoModel.from_pretrained(model_name,
                                           config=model_config)  # this is done to avoid data leakege within the model
    print("=" * 60)
    print(f" NOW IN FOLD NUMBER {fold_number}")
    print("=" * 60)

    X_train, X_test = input_data.iloc[list(train_index)], input_data.iloc[list(test_index)]
    y_train, y_test = target_data.iloc[list(train_index)], target_data.iloc[list(test_index)]

    # 获取测试样本的名称、类名和项目名
    X_test_names = df.iloc[list(test_index)]['test_name'].values
    X_test_classes = df.iloc[list(test_index)]['class_name'].values
    X_test_projects = df.iloc[list(test_index)]['project'].values

    X_train, X_valid, y_train, y_valid = train_test_split(X_train, y_train, random_state=49, test_size=0.2,
                                                          stratify=y_train)

    X_train, y_train, X_valid, y_valid = sampling(
        X_train, y_train, X_valid, y_valid)

    tokens_train, tokens_val, tokens_test = tokenize_data(
        X_train, X_valid, X_test)
    Y_train = pd.DataFrame(y_train)
    y_val = pd.DataFrame(y_valid)
    y_test = pd.DataFrame(y_test)

    Y_train.columns = ['which_tests']
    y_val.columns = ['which_tests']
    y_test.columns = ['which_tests']

    # convert labels of train, validation and test into tensors
    train_y = torch.tensor(Y_train['which_tests'].values)
    val_y = torch.tensor(y_val['which_tests'].values)
    test_y = torch.tensor(y_test['which_tests'].values)

    train_seq, train_mask, val_seq, val_mask, test_seq, test_mask = text_to_tensors(tokens_train, tokens_val,
                                                                                    tokens_test)

    # create data_loaders for train and validation dataset
    train_dataloader, val_dataloader = data_loaders(train_seq, train_mask, train_y, val_seq, val_mask, val_y)

    # compute the class weights
    class_weights = compute_class_weight('balanced', classes=np.unique(Y_train.values), y=np.ravel(Y_train.values))
    # convert list of class weights to a tensor
    weights = torch.tensor(class_weights, dtype=torch.float)

    # push to GPU
    weights = weights.to(device)

    # define the loss function
    cross_entropy = nn.NLLLoss(weight=weights)

    # number of training epochs
    epochs = 20

    print("Class Weights:", class_weights)

    model = BERT_Arch(auto_model)

    # push the model to GPU
    model = model.to(device)

    # define the optimizer
    optimizer = AdamW(model.parameters(), lr=1e-5)

    gc.collect()
    torch.cuda.empty_cache()
    # set initial loss to infinite
    best_valid_loss = float('inf')

    # empty lists to store training and validation loss of each epoch
    train_losses = []
    valid_losses = []

    # for each epoch
    for epoch in range(epochs):

        print('\n Epoch {:} / {:}'.format(epoch + 1, epochs))

        # train the model
        train_loss, _ = train()

        # evaluate the model
        valid_loss, _ = evaluate()

        # save the best model
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            torch.save(model.state_dict(), model_weights_path)

        # append training and validation loss
        train_losses.append(train_loss)
        valid_losses.append(valid_loss)

        print(f'\nTraining Loss: {train_loss:.3f}')
        print(f'Validation Loss: {valid_loss:.3f}')

    # load weights of best model
    model.load_state_dict(torch.load(model_weights_path))
    with torch.no_grad():
        preds, preds_proba = give_test_data_in_chunks(X_test)

    # 计算当前fold的评估指标
    y_test_np = test_y.numpy()
    accuracy, F1, Precision, Recall, auc, tn, fp, fn, tp = get_evaluation_scores_with_probs(
        y_test_np, preds, preds_proba
    )


    # 保存当前fold的预测结果（包含测试名、类名和项目名）
    fold_predictions = pd.DataFrame({
        'test_name': X_test_names,
        'class_name': X_test_classes,  # 添加类名
        'project': X_test_projects,     # 添加项目名
        'true_label': y_test_np,
        'predicted_label': preds,
        'probability_flaky': preds_proba[:, 1],  # 预测为flaky的概率
        'probability_non_flaky': preds_proba[:, 0],  # 预测为非flaky的概率
        'fold_number': fold_number
    })
    all_predictions.append(fold_predictions)

    # 存储当前fold的结果
    fold_result = {
        'fold': fold_number,
        'accuracy': accuracy,
        'f1': F1,
        'precision': Precision,
        'recall': Recall,
        'auc': auc,
        'tn': tn,
        'fp': fp,
        'fn': fn,
        'tp': tp,
        'fold_time': time.time() - fold_start_time
    }
    fold_results.append(fold_result)

    # 累积混淆矩阵
    TN = TN + tn
    FP = FP + fp
    FN = FN + fn
    TP = TP + tp

    # 保存checkpoint
    save_checkpoint(fold_number + 1, TN, FP, FN, TP, fold_results, all_predictions)

    del model
    torch.cuda.empty_cache()

    fold_number = fold_number + 1

# 合并所有fold的预测结果
if all_predictions:
    final_predictions_df = pd.concat(all_predictions, ignore_index=True)

    # 保存预测结果到文件（包含所有信息）
    predictions_file = results_file.replace('.csv', '_predictions.csv')
    final_predictions_df.to_csv(predictions_file, index=False)
    print(f"\nPredictions saved to: {predictions_file}")

    # 保存简化版本（包含测试名、类名、项目名和预测结果）
    simplified_predictions = final_predictions_df[['test_name', 'class_name', 'project', 'predicted_label', 'true_label', 'fold_number']]
    simplified_file = results_file.replace('.csv', '_simplified_predictions.csv')
    simplified_predictions.to_csv(simplified_file, index=False)
    print(f"Simplified predictions saved to: {simplified_file}")

    # 按测试名分组，显示每个测试在不同fold中的预测情况（包含类名和项目名）
    test_summary = final_predictions_df.groupby(['test_name', 'class_name', 'project']).agg({
        'predicted_label': ['count', 'mean'],  # 出现次数和平均预测值
        'true_label': 'first'  # 真实标签（应该是一致的）
    }).round(3)
    test_summary.columns = ['appearance_count', 'avg_prediction', 'true_label']
    test_summary_file = results_file.replace('.csv', '_test_summary.csv')
    test_summary.to_csv(test_summary_file)
    print(f"Test summary saved to: {test_summary_file}")

    # 按项目分析结果
    project_performance = final_predictions_df.groupby('project').apply(
        lambda x: pd.Series({
            'accuracy': (x['predicted_label'] == x['true_label']).mean(),
            'total_samples': len(x),
            'flaky_count': (x['true_label'] == 1).sum(),
            'predicted_flaky_count': (x['predicted_label'] == 1).sum()
        })
    ).reset_index()
    project_performance_file = results_file.replace('.csv', '_project_performance.csv')
    project_performance.to_csv(project_performance_file, index=False)
    print(f"Project performance saved to: {project_performance_file}")

    # 按类名分析结果
    class_performance = final_predictions_df.groupby('class_name').apply(
        lambda x: pd.Series({
            'accuracy': (x['predicted_label'] == x['true_label']).mean(),
            'total_samples': len(x),
            'flaky_count': (x['true_label'] == 1).sum(),
            'predicted_flaky_count': (x['predicted_label'] == 1).sum()
        })
    ).reset_index()
    class_performance_file = results_file.replace('.csv', '_class_performance.csv')
    class_performance.to_csv(class_performance_file, index=False)
    print(f"Class performance saved to: {class_performance_file}")


# 计算总体性能指标（包括AUC）
# 注意：总体AUC需要所有fold的预测结果，这里我们使用每个fold的AUC平均值
if fold_results:
    avg_auc = np.mean([r['auc'] for r in fold_results])
    overall_accuracy, overall_F1, overall_Precision, overall_Recall = get_evaluation_scores(TN, FP, FN, TP)


    print(f"Overall F1 Score:  {overall_F1:.4f}")
    print(f"Overall Precision: {overall_Precision:.4f}")
    print(f"Overall Recall:    {overall_Recall:.4f}")
    print(f"Average AUC:       {avg_auc:.4f}")
    print(f"\nTotal Confusion Matrix:")
    print(f"TN: {TN}, FP: {FP}")
    print(f"FN: {FN}, TP: {TP}")

    # 打印每个fold的详细结果
    print("\nDetailed Results per Fold:")
    print("-" * 80)
    results_df = pd.DataFrame(fold_results)
    print(results_df.to_string(index=False))
    print("-" * 80)

    # 保存结果到CSV，包含每个fold的详细信息
    results_df.to_csv(results_file.replace('.csv', '_detailed.csv'), index=False)

    # 保存总体结果
    result = pd.DataFrame([{
        'Accuracy': overall_accuracy,
        'F1': overall_F1,
        'Precision': overall_Precision,
        'Recall': overall_Recall,
        'AUC': avg_auc,
        'TN': TN,
        'FP': FP,
        'FN': FN,
        'TP': TP
    }])
    result.to_csv(results_file, index=False)

    # 打印每个fold的运行时间
    print(f"\nFold Times:")
    for r in fold_results:
        print(f"Fold {r['fold']}: {r['fold_time']:.2f} seconds")

print("The process is completed in : (%s) seconds. " % round((time.time() - execution_time), 5))
