import os
import json
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

META_FILE = "data/meta.csv"
CHECKPOINT_DIR = "checkpoints_new"

# --------------------
# Dataset
# --------------------
class KeystrokeDataset(Dataset):
    def __init__(self, meta_file, max_len=200):
        self.meta = pd.read_csv(meta_file)
        self.max_len = max_len

        self.samples = []
        for _, row in self.meta.iterrows():
            file_path = row["file_path"]
            if not os.path.exists(file_path):
                continue
            with open(file_path, "r") as f:
                session_data = json.load(f)
            for phrase in session_data:
                timings = phrase.get("timings", [])
                if not timings:
                    continue
                self.samples.append({"user_id": str(row["user_id"]), "timings": timings})

        self.user2idx = {u: i for i, u in enumerate(sorted(set(s["user_id"] for s in self.samples)))}
        self.idx2user = {i: u for u, i in self.user2idx.items()}

        # Group indices by user for easy pair sampling
        self.user_indices = {}
        for i, s in enumerate(self.samples):
            uid = self.user2idx[s["user_id"]]
            self.user_indices.setdefault(uid, []).append(i)

    def __len__(self):
        return len(self.samples)

    def pad_seq(self, seq):
        seq = seq[:self.max_len]
        if len(seq) < self.max_len:
            seq += [0.0] * (self.max_len - len(seq))
        return torch.tensor(seq, dtype=torch.float32)

    def __getitem__(self, idx):
        # Sample a positive pair
        x1 = self.pad_seq(self.samples[idx]["timings"])
        uid = self.user2idx[self.samples[idx]["user_id"]]

        # Positive pair (same user)
        pos_idx = random.choice(self.user_indices[uid])
        x2 = self.pad_seq(self.samples[pos_idx]["timings"])
        label = torch.tensor(1.0)

        # 50% chance to swap with hard negative (different user)
        if random.random() > 0.5:
            neg_uid = random.choice([u for u in self.user_indices if u != uid])
            neg_idx = random.choice(self.user_indices[neg_uid])
            x2 = self.pad_seq(self.samples[neg_idx]["timings"])
            label = torch.tensor(0.0)

        return x1, x2, label

# --------------------
# Transformer Encoder
# --------------------
class TransformerEncoder(nn.Module):
    def __init__(self, d_model=64, nhead=4, num_layers=2, max_len=200):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model * max_len, 128)

    def forward(self, x):
        x = x.unsqueeze(-1)
        x = self.input_proj(x)
        x = self.transformer(x)
        x = x.flatten(1)
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)

# --------------------
# Siamese Network
# --------------------
class SiameseNetwork(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, x1, x2):
        z1 = self.encoder(x1)
        z2 = self.encoder(x2)
        return z1, z2

# --------------------
# Contrastive Loss
# --------------------
def contrastive_loss(z1, z2, label, margin=1.0):
    dist = F.pairwise_distance(z1, z2)
    loss = torch.mean((1 - label) * torch.pow(dist, 2) +
                      label * torch.pow(torch.clamp(margin - dist, min=0.0), 2))
    return loss

# --------------------
# Memory-efficient Evaluation
# --------------------
def evaluate(model, loader, device, num_pairs=50000):
    model.eval()
    embeddings, labels = [], []

    with torch.no_grad():
        for x1, x2, label in loader:
            x1 = x1.to(device)
            z = model.encoder(x1)
            embeddings.append(z.cpu())
            labels.extend(label.tolist())

    embeddings = torch.cat(embeddings, dim=0)
    labels = np.array(labels)
    N = embeddings.shape[0]

    sims, y_true = [], []
    for _ in range(num_pairs):
        i, j = random.randint(0, N-1), random.randint(0, N-1)
        if i == j:
            continue
        sim = torch.matmul(embeddings[i], embeddings[j])
        sims.append(sim.item())
        y_true.append(1 if labels[i] == labels[j] else 0)

    auc = roc_auc_score(y_true, sims)
    fpr, tpr, thresholds = roc_curve(y_true, sims)
    eer = fpr[np.nanargmin(np.abs(fpr - (1 - tpr)))]
    return auc, eer

# --------------------
# Training Loop
# --------------------
def train_model(meta_file, num_epochs=20, batch_size=32, lr=1e-3, patience=5):
    dataset = KeystrokeDataset(meta_file)
    val_size = int(0.2 * len(dataset))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    encoder = TransformerEncoder()
    model = SiameseNetwork(encoder)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2, eta_min=1e-6)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    best_auc = 0
    epochs_no_improve = 0

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for x1, x2, label in train_loader:
            x1, x2, label = x1.to(device), x2.to(device), label.to(device)
            z1, z2 = model(x1, x2)
            loss = contrastive_loss(z1, z2, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        scheduler.step()
        auc, eer = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1}: Loss={avg_loss:.4f} | Val AUC={auc:.4f} | Val EER={eer:.4f}")

        # Save checkpoint
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"model_epoch{epoch+1}.pth")
        torch.save({"epoch": epoch+1, "model_state": model.state_dict()}, ckpt_path)

        # Early stopping
        if auc > best_auc:
            best_auc = auc
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"⏹ Early stopping at epoch {epoch+1}, best AUC={best_auc:.4f}")
                break

if __name__ == "__main__":
    train_model(META_FILE, num_epochs=20, batch_size=32, patience=5)
