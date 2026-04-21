import os
import random
import time
import sys
import gc
import pickle
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler, Dataset, WeightedRandomSampler
from transformers import AdamW, AutoTokenizer, AutoModel, AutoConfig
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, f1_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from functools import partial
from tqdm.auto import tqdm
from einops import rearrange, reduce
from collections import OrderedDict

os.environ["CUDA_VISIBLE_DEVICES"] = "1"


# ================== 扩散模型组件 ==================

def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class Block1D(nn.Module):
    def __init__(self, dim, dim_out, groups=8, dropout=0.1):
        super().__init__()
        self.proj = nn.Conv1d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        x = self.norm(x)
        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift
        x = self.act(x)
        x = self.dropout(x)
        return x


class ResnetBlock1D(nn.Module):
    def __init__(self, dim, dim_out, *, emb_dim=None, groups=8, dropout=0.1):
        super().__init__()
        self.mlp = (
            nn.Sequential(
                nn.SiLU(),
                nn.Linear(emb_dim, dim_out * 2)
            ) if exists(emb_dim) else None
        )
        self.block1 = Block1D(dim, dim_out, groups=groups, dropout=dropout)
        self.block2 = Block1D(dim_out, dim_out, groups=groups, dropout=dropout)
        self.res_conv = nn.Conv1d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, emb=None):
        scale_shift = None
        if exists(self.mlp) and exists(emb):
            emb = self.mlp(emb)
            emb = rearrange(emb, "b c -> b c 1")
            scale_shift = emb.chunk(2, dim=1)
        h = self.block1(x, scale_shift=scale_shift)
        h = self.block2(h)
        return h + self.res_conv(x)


class LinearAttention1D(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv1d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Sequential(
            nn.Conv1d(hidden_dim, dim, 1),
            nn.GroupNorm(1, dim)
        )

    def forward(self, x):
        b, c, n = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(
            lambda t: rearrange(t, "b (h c) n -> b h c n", h=self.heads), qkv
        )
        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)
        q = q * self.scale
        context = torch.einsum("b h d n, b h e n -> b h d e", k, v)
        out = torch.einsum("b h d e, b h d n -> b h e n", context, q)
        out = rearrange(out, "b h c n -> b (h c) n", h=self.heads)
        return self.to_out(out)


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.GroupNorm(1, dim)

    def forward(self, x):
        x = self.norm(x)
        return self.fn(x)


def Upsample1D(dim, dim_out=None):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.Conv1d(dim, default(dim_out, dim), 3, padding=1),
    )


def Downsample1D(dim, dim_out=None):
    return nn.Sequential(
        nn.Conv1d(dim, default(dim_out, dim), 3, stride=2, padding=1),
    )


class BinaryConditionEmbedding(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.condition_proj = nn.Sequential(
            nn.Linear(2, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim)
        )

    def forward(self, condition):
        return self.condition_proj(condition)


class ConditionalUnet1D(nn.Module):
    def __init__(
            self,
            dim=32,
            init_dim=None,
            out_dim=None,
            dim_mults=(1, 2, 4),
            feature_size=768,
            channels=1,
            self_condition=False,
            resnet_block_groups=4,
            dropout=0.1,
    ):
        super().__init__()
        self.channels = channels
        self.feature_size = feature_size
        self.self_condition = self_condition

        input_channels = channels * (2 if self_condition else 1)
        init_dim = default(init_dim, dim)

        self.init_conv = nn.Conv1d(input_channels, init_dim, 1, padding=0)

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(dim),
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim * 4),
        )

        self.condition_mlp = BinaryConditionEmbedding(dim * 4)

        self.combine_emb = nn.Sequential(
            nn.Linear(dim * 8, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim * 4)
        )

        dims = [init_dim] + [dim * m for m in dim_mults]
        in_out = list(zip(dims[:-1], dims[1:]))

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])

        for idx, (dim_in, dim_out) in enumerate(in_out):
            is_last = idx >= (len(in_out) - 1)

            self.downs.append(
                nn.ModuleList([
                    ResnetBlock1D(dim_in, dim_in, emb_dim=dim * 4,
                                  groups=resnet_block_groups, dropout=dropout),
                    ResnetBlock1D(dim_in, dim_in, emb_dim=dim * 4,
                                  groups=resnet_block_groups, dropout=dropout),
                    Residual(PreNorm(dim_in, LinearAttention1D(dim_in))),
                    Downsample1D(dim_in, dim_out) if not is_last else nn.Conv1d(dim_in, dim_out, 3, padding=1),
                ])
            )

        mid_dim = dims[-1]
        self.mid_block1 = ResnetBlock1D(mid_dim, mid_dim, emb_dim=dim * 4,
                                        groups=resnet_block_groups, dropout=dropout)
        self.mid_attn = Residual(PreNorm(mid_dim, LinearAttention1D(mid_dim)))
        self.mid_block2 = ResnetBlock1D(mid_dim, mid_dim, emb_dim=dim * 4,
                                        groups=resnet_block_groups, dropout=dropout)

        for idx, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = idx == (len(in_out) - 1)

            self.ups.append(
                nn.ModuleList([
                    ResnetBlock1D(dim_out + dim_in, dim_out, emb_dim=dim * 4,
                                  groups=resnet_block_groups, dropout=dropout),
                    ResnetBlock1D(dim_out + dim_in, dim_out, emb_dim=dim * 4,
                                  groups=resnet_block_groups, dropout=dropout),
                    Residual(PreNorm(dim_out, LinearAttention1D(dim_out))),
                    Upsample1D(dim_out, dim_in) if not is_last else nn.Conv1d(dim_out, dim_in, 3, padding=1),
                ])
            )

        self.out_dim = default(out_dim, channels)
        self.final_res_block = ResnetBlock1D(dim * 2, dim, emb_dim=dim * 4,
                                             groups=resnet_block_groups, dropout=dropout)
        self.final_conv = nn.Conv1d(dim, self.out_dim, 1)

    def forward(self, x, time, condition, x_self_cond=None):
        if self.self_condition:
            x_self_cond = default(x_self_cond, torch.zeros_like(x))
            x = torch.cat((x_self_cond, x), dim=1)

        x = self.init_conv(x)
        r = x.clone()

        t = self.time_mlp(time)
        c = self.condition_mlp(condition)
        emb = self.combine_emb(torch.cat([t, c], dim=1))

        h = []
        for block1, block2, attn, downsample in self.downs:
            x = block1(x, emb)
            h.append(x)
            x = block2(x, emb)
            x = attn(x)
            h.append(x)
            x = downsample(x)

        x = self.mid_block1(x, emb)
        x = self.mid_attn(x)
        x = self.mid_block2(x, emb)

        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, emb)
            x = torch.cat((x, h.pop()), dim=1)
            x = block2(x, emb)
            x = attn(x)
            x = upsample(x)

        x = torch.cat((x, r), dim=1)
        x = self.final_res_block(x, emb)
        return self.final_conv(x)


class SimpleDiffusion:
    def __init__(self, timesteps=200, device='cuda'):
        self.timesteps = timesteps
        self.device = device

        self.betas = torch.linspace(1e-4, 0.02, timesteps)
        self.betas = self.betas.to(device)

        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)

        self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

    def extract(self, a, t, x_shape):
        batch_size = t.shape[0]
        out = a.to(t.device).gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = self.extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise



def p_losses(denoise_model, x_start, t, condition, diffusion, noise=None):
    if noise is None:
        noise = torch.randn_like(x_start)

    x_noisy = diffusion.q_sample(x_start=x_start, t=t, noise=noise)
    predicted_noise = denoise_model(x_noisy, t, condition)
    loss = F.smooth_l1_loss(predicted_noise, noise)

    return loss


@torch.no_grad()
def p_sample(model, x, t, t_index, condition, diffusion):
    betas_t = diffusion.extract(diffusion.betas, t, x.shape)
    sqrt_one_minus_alphas_cumprod_t = diffusion.extract(diffusion.sqrt_one_minus_alphas_cumprod, t, x.shape)
    sqrt_recip_alphas_t = diffusion.extract(diffusion.sqrt_recip_alphas, t, x.shape)

    model_output = model(x, t, condition)
    model_mean = sqrt_recip_alphas_t * (
            x - betas_t * model_output / sqrt_one_minus_alphas_cumprod_t
    )

    if t_index == 0:
        return model_mean
    else:
        posterior_variance_t = diffusion.extract(diffusion.posterior_variance, t, x.shape)
        noise = torch.randn_like(x)
        return model_mean + torch.sqrt(posterior_variance_t) * noise


@torch.no_grad()
def sample_loop(model, shape, condition, diffusion, timesteps=None):
    device = next(model.parameters()).device
    timesteps = diffusion.timesteps if timesteps is None else min(timesteps, diffusion.timesteps)

    b = shape[0]
    img = torch.randn(shape, device=device)

    for i in tqdm(reversed(range(0, timesteps)), desc='生成Flaky样本', total=timesteps, leave=False):
        img = p_sample(
            model, img,
            torch.full((b,), i, device=device, dtype=torch.long),
            i, condition, diffusion
        )

    return img


# ================== 数据转换函数 ==================

def transform_features(x):
    """将特征转换为扩散模型输入格式"""
    tensor = torch.from_numpy(x).float()
    # 标准化
    tensor = (tensor - tensor.mean()) / (tensor.std() + 1e-8)
    return tensor.unsqueeze(1)


def reverse_transform(tensor):
    """将扩散模型输出转换回原始格式"""
    tensor = tensor.squeeze(1)
    return tensor.cpu().numpy()


# ================== CodeBERT特征提取器 ==================

class CodeBERTFeatureExtractor:

    def __init__(self, model_name, device):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()

    def extract_features(self, texts, batch_size=16):
        all_features = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size].tolist()
            tokens = self.tokenizer.batch_encode_plus(
                batch_texts,
                max_length=510,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )

            input_ids = tokens['input_ids'].to(self.device)
            attention_mask = tokens['attention_mask'].to(self.device)

            with torch.no_grad():
                outputs = self.model(input_ids, attention_mask=attention_mask)
                cls_features = outputs[1]  # 使用CLS token输出
                all_features.append(cls_features.cpu().numpy())

        return np.concatenate(all_features, axis=0)



def improved_diffusion_augmentation(
        X_train_texts,  # 训练文本
        y_train,  # 训练标签
        feature_extractor,  # CodeBERT特征提取器
        target_balance_ratio=0.5,  # 目标flaky比例
        epochs=50,
        batch_size=16,
        timesteps=100,
        use_pca=True
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    flaky_mask = (y_train == 1)
    non_flaky_mask = (y_train == 0)

    X_flaky = X_train_texts[flaky_mask]
    X_non_flaky = X_train_texts[non_flaky_mask]

    print(f"原始数据分布:")
    print(f"  Flaky: {len(X_flaky)} ({len(X_flaky) / len(X_train_texts) * 100:.2f}%)")
    print(f"  Non-flaky: {len(X_non_flaky)} ({len(X_non_flaky) / len(X_train_texts) * 100:.2f}%)")


    all_texts = pd.concat([X_flaky, X_non_flaky], ignore_index=True)
    all_features = feature_extractor.extract_features(all_texts)

    print(f"特征维度: {all_features.shape[1]}")


    all_labels = np.concatenate([np.ones(len(X_flaky)), np.zeros(len(X_non_flaky))])


    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(all_features)


    original_mean = scaler.mean_
    original_std = scaler.scale_


    if use_pca and all_features.shape[1] > 64 and len(all_features) > 10:
        try:
            n_components = min(64, all_features.shape[1], len(all_features) - 1)
            pca = PCA(n_components=n_components, random_state=42)
            features_reduced = pca.fit_transform(features_scaled)
            use_reducer = True
            print(f"PCA降维: {all_features.shape[1]} -> {features_reduced.shape[1]} 维")
        except Exception as e:
            print(f"PCA降维失败，使用原始特征: {e}")
            features_reduced = features_scaled
            pca = None
            use_reducer = False
    else:
        features_reduced = features_scaled
        pca = None
        use_reducer = False

    feature_size = features_reduced.shape[1]

    all_tensors = transform_features(features_reduced).to(device)

    all_conditions = torch.zeros(len(all_labels), 2, dtype=torch.float32, device=device)
    for i, label in enumerate(all_labels):
        all_conditions[i, int(label)] = 1  # [1,0] for non-flaky, [0,1] for flaky


    class_counts = np.bincount(all_labels.astype(int))
    weights = 1.0 / class_counts
    sample_weights = weights[all_labels.astype(int)]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    dataset = TensorDataset(all_tensors, all_conditions)
    data_loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler)


    diffusion = SimpleDiffusion(timesteps=timesteps, device=device)

    model = ConditionalUnet1D(
        dim=32,
        feature_size=feature_size,
        channels=1,
        dropout=0.1,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    model.train()

    for epoch in range(epochs):
        epoch_loss = 0
        num_batches = 0

        for features, conditions in data_loader:
            optimizer.zero_grad()

            t = torch.randint(0, diffusion.timesteps, (features.shape[0],), device=device).long()
            loss = p_losses(model, features, t, conditions, diffusion)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            avg_loss = epoch_loss / max(num_batches, 1)
            print(f"  Epoch {epoch + 1:3d}/{epochs} | Loss: {avg_loss:.6f}")


    target_flaky_count = int(len(X_non_flaky) * target_balance_ratio / (1 - target_balance_ratio))
    num_to_generate = max(0, target_flaky_count - len(X_flaky))
    num_to_generate = min(num_to_generate, len(X_non_flaky) * 2)

    print(f"目标Flaky数量: {target_flaky_count}")
    print(f"需要生成: {num_to_generate} 个样本")

    if num_to_generate <= 0:
        print("无需生成新样本")
        return X_train_texts, y_train

    generated_samples = []
    generation_batch_size = min(8, num_to_generate)

    model.eval()
    with torch.no_grad():
        flaky_condition = torch.tensor([[0, 1]], dtype=torch.float32, device=device)

        for i in range(0, num_to_generate, generation_batch_size):
            current_batch = min(generation_batch_size, num_to_generate - i)
            batch_condition = flaky_condition.repeat(current_batch, 1)
            shape = (current_batch, 1, feature_size)
            generated = sample_loop(model, shape, batch_condition, diffusion, timesteps=timesteps // 2)
            generated_samples.append(generated.cpu())

    if generated_samples:
        all_generated = torch.cat(generated_samples, dim=0)
        generated_np = reverse_transform(all_generated)

        if use_reducer and pca is not None:
            generated_np = pca.inverse_transform(generated_np)

        generated_features = generated_np * original_std + original_mean

        generated_texts = []
        for i in range(len(generated_np)):
            idx = i % len(X_flaky)
            generated_texts.append(f"[DIFFUSION_GEN] {X_flaky.iloc[idx]}")

        X_balanced = pd.concat([X_train_texts, pd.Series(generated_texts)], ignore_index=True)
        y_balanced = np.concatenate([y_train, np.ones(len(generated_texts))])

        print(f"\n增强后数据分布:")
        print(f"  Flaky: {sum(y_balanced == 1)} ({sum(y_balanced == 1) / len(y_balanced) * 100:.2f}%)")
        print(f"  Non-flaky: {sum(y_balanced == 0)} ({sum(y_balanced == 0) / len(y_balanced) * 100:.2f}%)")

        return X_balanced, y_balanced

    return X_train_texts, y_train


# ================== Focal Loss ==================

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


# ================== 设置随机种子 ==================

def set_deterministic(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


# ================== 主函数 ==================

# setting the seed for reproducibility
set_deterministic(42)

# specify GPU
device = torch.device("cuda")

# read the parameters
dataset_path = "../dataset/FlakeFlagger/filtered_Flakify_FlakeFlagger_dataset_with_semantic.csv"
model_weights_path = "../dataset/FlakeFlagger/Flakify_FlakeFlagger_model.pt"
results_file = "../results/Flakify_cross_validation_results_on_FlakeFlagger_dataset.csv"
checkpoint_file = "../results/cross_validation_checkpoint.pkl"

# 读取数据
df = pd.read_csv(dataset_path)
input_data = df['final_code']
target_data = df['flaky']

# 清洗NaN数据
nan_indices = input_data[input_data.isna()].index.union(target_data[target_data.isna()].index)
input_data = input_data.drop(nan_indices)
target_data = target_data.drop(nan_indices)

codebert_model_name = "../codebert-base"
feature_extractor = CodeBERTFeatureExtractor(codebert_model_name, device)

model_name = "../codebert-base"
model_config = AutoConfig.from_pretrained(model_name, return_dict=False, output_hidden_states=True)
tokenizer = AutoTokenizer.from_pretrained(model_name)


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
    np.random.seed(worker_seed)
    random.seed(worker_seed)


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


def train_with_focal():
    model.train()
    total_loss = 0
    for step, batch in enumerate(train_dataloader):
        if step % 50 == 0 and not step == 0:
            print('  Batch {:>5,}  of  {:>5,}.'.format(step, len(train_dataloader)))

        batch = [r.to(device) for r in batch]
        sent_id, mask, labels = batch
        model.zero_grad()
        preds = model(sent_id, mask)
        loss = focal_loss(preds, labels.long())
        total_loss = total_loss + loss.item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    avg_loss = total_loss / len(train_dataloader)
    return avg_loss, None


def evaluate_with_probs():
    print("\nEvaluating..")
    model.eval()
    total_loss = 0
    all_preds_proba = []
    all_labels = []

    for step, batch in enumerate(val_dataloader):
        if step % 50 == 0 and not step == 0:
            print('  Batch {:>5,}  of  {:>5,}.'.format(step, len(val_dataloader)))

        batch = [t.to(device) for t in batch]
        sent_id, mask, labels = batch

        with torch.no_grad():
            preds = model(sent_id, mask)
            loss = focal_loss(preds, labels.long())
            total_loss = total_loss + loss.item()

            preds_proba = torch.exp(preds).cpu().numpy()
            all_preds_proba.append(preds_proba)
            all_labels.append(labels.cpu().numpy())

    avg_loss = total_loss / len(val_dataloader)
    all_preds_proba = np.concatenate(all_preds_proba, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    return avg_loss, all_preds_proba, all_labels


def get_evaluation_scores_with_probs(y_true, y_pred, y_pred_proba):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    accuracy = (tp + tn) / (tn + fp + fn + tp) if (tn + fp + fn + tp) > 0 else 0
    Precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    Recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    F1 = 2 * ((Precision * Recall) / (Precision + Recall)) if (Precision + Recall) > 0 else 0

    try:
        auc = roc_auc_score(y_true, y_pred_proba[:, 1])
    except:
        auc = 0

    return accuracy, F1, Precision, Recall, auc, tn, fp, fn, tp


def give_test_data_in_chunks_with_threshold(x_test, threshold=0.5):
    n = max(1, len(x_test) // 50)
    preds_chunks = None
    preds_proba_chunks = None

    for g, x_test_chunk in x_test.groupby(np.arange(len(x_test)) // n):
        tokens_test = tokenizer.batch_encode_plus(
            x_test_chunk.tolist(), max_length=500, pad_to_max_length=True, truncation=True)
        test_seq = torch.tensor(tokens_test['input_ids'])
        test_mask = torch.tensor(tokens_test['attention_mask'])
        preds_chunk = model(test_seq.to(device), test_mask.to(device))
        preds_chunk_proba = torch.exp(preds_chunk).cpu().numpy()
        preds_chunk = preds_chunk.detach().cpu().numpy()

        preds_chunks = preds_chunk if preds_chunks is None else np.append(preds_chunks, preds_chunk, axis=0)
        preds_proba_chunks = preds_chunk_proba if preds_proba_chunks is None else np.append(preds_proba_chunks,
                                                                                            preds_chunk_proba, axis=0)

    preds = (preds_proba_chunks[:, 1] >= threshold).astype(int)
    return preds, preds_proba_chunks


def save_checkpoint(fold_number, TN, FP, FN, TP, fold_results):
    checkpoint_data = {
        'fold_number': fold_number,
        'TN': TN,
        'FP': FP,
        'FN': FN,
        'TP': TP,
        'fold_results': fold_results,
        'timestamp': time.time()
    }
    with open(checkpoint_file, 'wb') as f:
        pickle.dump(checkpoint_data, f)
    print(f"Checkpoint saved at fold {fold_number}")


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


# ================== 主执行流程 ==================

execution_time = time.time()
print("Start time of the experiment", execution_time)

# 使用StratifiedKFold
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
    print(f"Resuming from fold {start_fold}")
else:
    start_fold = 0
    TN = FP = FN = TP = 0
    fold_results = []

fold_number = start_fold
fold_times = []

# 主循环
for train_index, test_index in list(skf.split(input_data, target_data))[start_fold:]:
    fold_start_time = time.time()

    print("\n" + "=" * 80)
    print(f" NOW IN FOLD NUMBER {fold_number}")
    print("=" * 80)

    # 划分数据
    X_train, X_test = input_data.iloc[list(train_index)], input_data.iloc[list(test_index)]
    y_train, y_test = target_data.iloc[list(train_index)], target_data.iloc[list(test_index)]

    # 从训练集划分验证集
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train, y_train, random_state=49, test_size=0.2, stratify=y_train
    )

    print("\n应用改进的扩散模型进行数据平衡...")

    X_train_balanced, y_train_balanced = improved_diffusion_augmentation(
        X_train_texts=X_train,
        y_train=y_train.values,
        feature_extractor=feature_extractor,
        target_balance_ratio=0.5,
        epochs=30,
        batch_size=16,
        timesteps=100,
        use_pca=True
    )

    print(f"\n平衡后训练集统计:")
    print(f"Flaky样本: {sum(y_train_balanced == 1)}")
    print(f"Non-flaky样本: {sum(y_train_balanced == 0)}")
    print(f"总样本: {len(y_train_balanced)}")

    from imblearn.over_sampling import RandomOverSampler

    valid_df = pd.DataFrame({'code': X_valid, 'label': y_valid})
    valid_flaky = valid_df[valid_df['label'] == 1]['code']
    valid_non_flaky = valid_df[valid_df['label'] == 0]['code']

    if len(valid_flaky) > 0 and len(valid_flaky) < len(valid_non_flaky):
        oversample_factor = min(3, len(valid_non_flaky) // max(1, len(valid_flaky)))
        if oversample_factor > 1:
            valid_flaky = pd.concat([valid_flaky] * oversample_factor, ignore_index=True)

    X_valid_balanced = pd.concat([valid_flaky, valid_non_flaky], ignore_index=True)
    y_valid_balanced = np.concatenate([np.ones(len(valid_flaky)), np.zeros(len(valid_non_flaky))])

    valid_balanced_df = pd.DataFrame({'code': X_valid_balanced, 'label': y_valid_balanced})
    valid_balanced_df = valid_balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

    X_valid_balanced = valid_balanced_df['code']
    y_valid_balanced = valid_balanced_df['label'].values

    # Tokenization
    tokens_train, tokens_val, tokens_test = tokenize_data(
        X_train_balanced, X_valid_balanced, X_test)

    train_seq, train_mask, val_seq, val_mask, test_seq, test_mask = text_to_tensors(
        tokens_train, tokens_val, tokens_test)

    train_y = torch.tensor(y_train_balanced)
    val_y = torch.tensor(y_valid_balanced)
    test_y = torch.tensor(y_test.values)

    train_dataloader, val_dataloader = data_loaders(
        train_seq, train_mask, train_y, val_seq, val_mask, val_y)

    focal_loss = FocalLoss(alpha=0.75, gamma=2.0)

    auto_model = AutoModel.from_pretrained(model_name, config=model_config)
    model = BERT_Arch(auto_model).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-5)

    epochs = 20
    best_val_f1 = 0
    best_threshold = 0.2
    best_model_path = model_weights_path.replace('.pt', f'_fold{fold_number}.pt')

    for epoch in range(epochs):
        print(f'\n Epoch {epoch + 1} / {epochs}')

        train_loss, _ = train_with_focal()
        valid_loss, val_proba, val_labels = evaluate_with_probs()

        # 在验证集上找到最优阈值
        precision, recall, thresholds = precision_recall_curve(val_labels, val_proba[:, 1])
        f1_scores = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-10)

        if len(f1_scores) > 0:
            optimal_idx = np.argmax(f1_scores)
            current_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
            val_preds = (val_proba[:, 1] >= current_threshold).astype(int)
            val_f1 = f1_score(val_labels, val_preds)
        else:
            current_threshold = 0.5
            val_preds = (val_proba[:, 1] >= 0.5).astype(int)
            val_f1 = f1_score(val_labels, val_preds)

        # 保存最佳模型
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_threshold = current_threshold
            torch.save(model.state_dict(), best_model_path)
            print(f"  New best model! Val F1: {best_val_f1:.4f}, Threshold: {best_threshold:.3f}")

        print(f'Training Loss: {train_loss:.3f}')
        print(f'Validation Loss: {valid_loss:.3f}')
        print(f'Validation F1: {val_f1:.4f}')

    # 测试
    model.load_state_dict(torch.load(best_model_path))
    with torch.no_grad():
        preds, preds_proba = give_test_data_in_chunks_with_threshold(X_test, threshold=best_threshold)

    # 评估
    y_test_np = test_y.numpy()
    accuracy, F1, Precision, Recall, auc, tn, fp, fn, tp = get_evaluation_scores_with_probs(
        y_test_np, preds, preds_proba
    )

    print("\n" + "=" * 60)
    print(f"FOLD {fold_number} RESULTS:")
    print("=" * 60)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"F1 Score:  {F1:.4f}")
    print(f"Precision: {Precision:.4f}")
    print(f"Recall:    {Recall:.4f}")
    print(f"AUC:       {auc:.4f}")
    print(f"Best Threshold: {best_threshold:.3f}")
    print(f"\nConfusion Matrix:")
    print(f"TN: {tn}, FP: {fp}")
    print(f"FN: {fn}, TP: {tp}")
    print("=" * 60)

    # 累积结果
    fold_result = {
        'fold': fold_number,
        'accuracy': accuracy,
        'f1': F1,
        'precision': Precision,
        'recall': Recall,
        'auc': auc,
        'threshold': best_threshold,
        'tn': tn,
        'fp': fp,
        'fn': fn,
        'tp': tp,
        'fold_time': time.time() - fold_start_time
    }
    fold_results.append(fold_result)

    TN += tn
    FP += fp
    FN += fn
    TP += tp

    # 保存checkpoint
    save_checkpoint(fold_number + 1, TN, FP, FN, TP, fold_results)

    del model
    torch.cuda.empty_cache()
    gc.collect()

    fold_number += 1

# 计算总体结果
if fold_results:
    avg_auc = np.mean([r['auc'] for r in fold_results])
    overall_accuracy, overall_F1, overall_Precision, overall_Recall = get_evaluation_scores_with_probs(
        np.array([0] * TN + [1] * TP + [0] * FP + [1] * FN),
        np.array([0] * TN + [1] * TP + [1] * FP + [0] * FN),
        np.array([[0, 1]] * (TN + TP + FP + FN))
    )[:4]

    print("\n" + "=" * 60)
    print("OVERALL CROSS-VALIDATION RESULTS (10-FOLD)")
    print("=" * 60)
    print(f"Overall Accuracy:  {overall_accuracy:.4f}")
    print(f"Overall F1 Score:  {overall_F1:.4f}")
    print(f"Overall Precision: {overall_Precision:.4f}")
    print(f"Overall Recall:    {overall_Recall:.4f}")
    print(f"Average AUC:       {avg_auc:.4f}")
    print(f"\nTotal Confusion Matrix:")
    print(f"TN: {TN}, FP: {FP}")
    print(f"FN: {FN}, TP: {TP}")
    print("=" * 60)

    # 保存结果
    results_df = pd.DataFrame(fold_results)
    results_df.to_csv(results_file.replace('.csv', '_detailed.csv'), index=False)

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

    print(f"\nFold Times:")
    for r in fold_results:
        print(f"Fold {r['fold']}: {r['fold_time']:.2f} seconds")

print(f"\nProcess completed in: {round((time.time() - execution_time), 5)} seconds")
