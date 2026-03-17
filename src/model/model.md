# Malayalam Lip-Reading Model Specification

## Overview

This document defines the architecture, data pipeline, training configuration, and implementation
requirements for a Malayalam visual speech recognition (lip-reading) model. The model takes
pre-processed video clips of a speaker's lip region and facial landmarks as input, and outputs
a probability distribution over a fixed vocabulary of Malayalam words (classification).

The model uses a **dual-branch late-fusion architecture** combining a 3D CNN + BiGRU visual
encoder with a GRU-based landmark encoder, trained with cross-entropy loss.

---

## Problem Formulation

- **Task**: Multi-class word classification
- **Input**: One pre-segmented video clip corresponding to exactly one spoken Malayalam word
- **Output**: A probability distribution over `num_classes` Malayalam words
- **Loss**: `nn.CrossEntropyLoss` with label smoothing
- **Metric**: Top-1 accuracy and Top-5 accuracy

---

## Input Data Format

All input tensors are pre-computed and stored as PyTorch `.pt` files. Two tensors exist per clip.

### Lips Tensor

- **File pattern**: `clip_NNN_lips.pt`
- **Shape**: `(T, 1, 80, 160)` — T frames, 1 grayscale channel, height 80px, width 160px
- **Dtype**: `float32`
- **Value range**: `[0.0, 1.0]` (normalized pixel values)
- **Description**: Cropped and normalized mouth region across T frames

### Landmarks Tensor

- **File pattern**: `clip_NNN_landmarks.pt`
- **Shape**: `(T, N, 2)` — T frames, N landmark points, (x, y) coordinates
- **Dtype**: `float32`
- **Value range**: normalized (x, y) coordinates in `[0.0, 1.0]`
- **N**: Number of facial landmarks extracted (outer lips + inner lips + jawline subset from
  MediaPipe FaceLandmarker)
- **Description**: Frame-by-frame geometric motion of lip and jaw landmarks

### Variable-Length Sequences

`T` (number of frames) varies per clip and must be handled via padding. Clips should be
capped at `MAX_FRAMES = 75`. Clips longer than this should be **center-cropped** to 75 frames.
Clips shorter than `MIN_FRAMES = 4` should be discarded at dataset construction time.

---

## Dataset Structure

```
Preprocessed Dataset/
├── <word_1>/
│   ├── clip_001_lips.pt
│   ├── clip_001_landmarks.pt
│   ├── clip_002_lips.pt
│   └── clip_002_landmarks.pt
├── <word_2>/
│   └── ...
└── ...
```

Each subdirectory name is the Malayalam word (Unicode string). The directory name is the
ground-truth label. Build a sorted `word_to_idx` mapping from directory names to integer
indices. Save this mapping alongside the model checkpoint for use at inference time.

---

## Dataset Class

```python
class MalayalamLipDataset(Dataset):
    """
    Walks the preprocessed dataset directory and pairs every lips tensor
    with its corresponding landmarks tensor. Returns the raw tensors plus
    their true frame count so the collate function can apply masking.
    """

    def __init__(self, root_dir, word_to_idx, max_frames=75, min_frames=4):
        # root_dir   : path to "Preprocessed Dataset/"
        # word_to_idx: dict[str, int] mapping word folder name to class index
        # max_frames : clips longer than this are center-cropped
        # min_frames : clips shorter than this are skipped
        ...

    def __len__(self): ...

    def __getitem__(self, idx):
        # Returns: lips (T,1,80,160), landmarks (T,N,2), label (int), length (int)
        # length is the TRUE frame count AFTER any center-crop, before padding
        ...
```

**Center-crop logic** (apply inside `__getitem__` when `T > max_frames`):

```python
if T > max_frames:
    start = (T - max_frames) // 2
    lips = lips[start : start + max_frames]
    landmarks = landmarks[start : start + max_frames]
    T = max_frames
```

---

## Collate Function

Sequences in a batch have different T values. Pad all sequences in a batch to the longest T
in that batch. Do NOT pad globally to `MAX_FRAMES` — dynamic padding per batch is more
memory-efficient.

```python
def collate_fn(batch):
    # batch: list of (lips, landmarks, label, length)

    lips_list, lm_list, labels, lengths = zip(*batch)

    # Pad along the T dimension (dim=0) with value 0.0
    lips_padded = pad_sequence(lips_list, batch_first=True, padding_value=0.0)
    # Shape: (B, T_max, 1, 80, 160)

    lm_padded = pad_sequence(lm_list, batch_first=True, padding_value=0.0)
    # Shape: (B, T_max, N, 2)

    labels  = torch.tensor(labels,  dtype=torch.long)
    lengths = torch.tensor(lengths, dtype=torch.long)

    return lips_padded, lm_padded, labels, lengths
```

Pass this function to `DataLoader` via `collate_fn=collate_fn`.

---

## Model Architecture

### High-Level Structure

```
Lips branch:
  (B, T, 1, 80, 160)
      → 3D CNN Frontend        → (B, T', C)
      → Spatial flatten + proj → (B, T', 256)
      → pack_padded_sequence
      → Bi-GRU (2 layers)      → (B, T', 512)  [hidden*2 because bidirectional]
      → Masked mean pool        → (B, 256)  [project back down]

Landmarks branch:
  (B, T, N, 2)
      → Flatten N×2            → (B, T, N*2)
      → Linear(N*2, 64)        → (B, T, 64)
      → pack_padded_sequence
      → GRU (1 layer)          → (B, T, 64)
      → Masked mean pool        → (B, 64)

Fusion:
  concat([lips_out, lm_out])   → (B, 320)
      → LayerNorm(320)
      → Linear(320, 256) + ReLU + Dropout(0.4)
      → Linear(256, num_classes)
      → raw logits (no softmax — CrossEntropyLoss handles it)
```

---

### Branch 1: 3D CNN Frontend (Lips)

Three sequential STCNN (Spatiotemporal CNN) blocks. Each block:

```
Conv3D → BatchNorm3D → ReLU → MaxPool3D
```

**Block specifications:**

| Block | In channels | Out channels | Conv3D kernel   | Conv3D padding | Pool kernel      | Pool stride      |
|-------|-------------|--------------|-----------------|----------------|------------------|------------------|
| 1     | 1           | 32           | (3, 5, 5)       | (1, 2, 2)      | (1, 2, 2)        | (1, 2, 2)        |
| 2     | 32          | 64           | (3, 3, 3)       | (1, 1, 1)      | (1, 2, 2)        | (1, 2, 2)        |
| 3     | 64          | 96           | (3, 3, 3)       | (1, 1, 1)      | (1, 2, 2)        | (1, 2, 2)        |

Notes:
- Temporal kernel dimension is always 3 with padding 1 — this preserves T (no temporal pooling
  in the CNN frontend; temporal modeling is left to the BiGRU).
- Spatial pooling (2,2) at each block reduces 80×160 → 40×80 → 20×40 → 10×20.
- After 3 blocks the spatial volume per frame is 96 × 10 × 20 = 19,200. Flatten this to a
  vector per time step.
- Project flattened features: `Linear(19200, 256)` followed by `ReLU`.
- Output shape: `(B, T, 256)` where T is unchanged from the input (temporal dim is preserved).

---

### Branch 2: BiGRU Temporal Encoder (Lips)

Input: `(B, T, 256)` sequence from the CNN frontend.

Use `pack_padded_sequence` before the GRU and `pad_packed_sequence` after, passing `lengths`
to mask padded frames from the GRU state updates.

```
BiGRU:
  input_size  = 256
  hidden_size = 256   (each direction; total output dim = 512)
  num_layers  = 2
  dropout     = 0.3   (applied between GRU layers, not after last layer)
  bidirectional = True
  batch_first = True
```

After unpacking, apply **masked mean pooling** over T to get a fixed-size vector:

```python
# output: (B, T_padded, 512)
# lengths: (B,) true lengths
mask = torch.arange(output.size(1), device=output.device).unsqueeze(0) < lengths.unsqueeze(1)
# mask: (B, T_padded) boolean
output_masked = output * mask.unsqueeze(2).float()
lips_vec = output_masked.sum(dim=1) / lengths.unsqueeze(1).float()
# lips_vec: (B, 512)
```

Project down: `Linear(512, 256)` + `ReLU` → `(B, 256)`.

---

### Branch 3: GRU Landmark Encoder

Input: `(B, T, N, 2)` landmarks tensor.

Flatten the landmark dimension inside the forward pass:

```python
B, T, N, two = lm.shape
lm_flat = lm.view(B, T, N * 2)   # (B, T, N*2)
```

Project: `Linear(N*2, 64)` + `ReLU` → `(B, T, 64)`.

Use `pack_padded_sequence` with the same `lengths` tensor as the lips branch.

```
GRU:
  input_size  = 64
  hidden_size = 64
  num_layers  = 1
  bidirectional = False
  batch_first = True
```

Apply the same masked mean pooling as the lips branch.
Output: `(B, 64)`.

---

### Fusion and Classifier Head

```python
fused = torch.cat([lips_vec, lm_vec], dim=1)   # (B, 320)
fused = LayerNorm(320)(fused)
x = Linear(320, 256)(fused)
x = ReLU()(x)
x = Dropout(0.4)(x)
logits = Linear(256, num_classes)(x)            # (B, num_classes)
```

Return raw `logits`. Do not apply softmax inside the model — `CrossEntropyLoss` expects logits.

---

## Full Model Class Skeleton

```python
class MalayalamLipReader(nn.Module):
    def __init__(self, num_landmarks, num_classes):
        super().__init__()

        # --- Lips: 3D CNN frontend ---
        self.cnn3d = nn.Sequential(
            # Block 1
            nn.Conv3d(1, 32, kernel_size=(3,5,5), padding=(1,2,2)),
            nn.BatchNorm3d(32), nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1,2,2), stride=(1,2,2)),
            # Block 2
            nn.Conv3d(32, 64, kernel_size=(3,3,3), padding=(1,1,1)),
            nn.BatchNorm3d(64), nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1,2,2), stride=(1,2,2)),
            # Block 3
            nn.Conv3d(64, 96, kernel_size=(3,3,3), padding=(1,1,1)),
            nn.BatchNorm3d(96), nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1,2,2), stride=(1,2,2)),
        )
        self.cnn_proj = nn.Sequential(nn.Linear(96 * 10 * 20, 256), nn.ReLU())

        # --- Lips: BiGRU ---
        self.lips_gru = nn.GRU(
            input_size=256, hidden_size=256, num_layers=2,
            dropout=0.3, bidirectional=True, batch_first=True
        )
        self.lips_proj = nn.Sequential(nn.Linear(512, 256), nn.ReLU())

        # --- Landmarks: GRU ---
        self.lm_input_proj = nn.Sequential(nn.Linear(num_landmarks * 2, 64), nn.ReLU())
        self.lm_gru = nn.GRU(
            input_size=64, hidden_size=64, num_layers=1,
            bidirectional=False, batch_first=True
        )

        # --- Fusion classifier ---
        self.fusion = nn.Sequential(
            nn.LayerNorm(320),
            nn.Linear(320, 256), nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, lips, landmarks, lengths):
        # lips:      (B, T, 1, 80, 160)
        # landmarks: (B, T, N, 2)
        # lengths:   (B,) true frame counts (before padding)

        B, T = lips.shape[:2]

        # -- Lips CNN frontend --
        # Conv3D expects (B, C, T, H, W)
        x = lips.permute(0, 2, 1, 3, 4)          # (B, 1, T, 80, 160)
        x = self.cnn3d(x)                          # (B, 96, T, 10, 20)
        x = x.permute(0, 2, 1, 3, 4)              # (B, T, 96, 10, 20)
        x = x.contiguous().view(B, T, -1)          # (B, T, 19200)
        x = self.cnn_proj(x)                       # (B, T, 256)

        # -- Lips BiGRU --
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        gru_out, _ = self.lips_gru(packed)
        gru_out, _ = pad_packed_sequence(gru_out, batch_first=True)  # (B, T_pad, 512)
        lips_vec = self._masked_mean(gru_out, lengths)                # (B, 512)
        lips_vec = self.lips_proj(lips_vec)                           # (B, 256)

        # -- Landmarks GRU --
        lm_flat = landmarks.view(B, T, -1)                           # (B, T, N*2)
        lm_feat = self.lm_input_proj(lm_flat)                        # (B, T, 64)
        packed_lm = pack_padded_sequence(lm_feat, lengths.cpu(), batch_first=True, enforce_sorted=False)
        lm_out, _ = self.lm_gru(packed_lm)
        lm_out, _ = pad_packed_sequence(lm_out, batch_first=True)    # (B, T_pad, 64)
        lm_vec = self._masked_mean(lm_out, lengths)                   # (B, 64)

        # -- Fusion --
        fused = torch.cat([lips_vec, lm_vec], dim=1)                 # (B, 320)
        return self.fusion(fused)                                     # (B, num_classes)

    @staticmethod
    def _masked_mean(output, lengths):
        # output:  (B, T_padded, H)
        # lengths: (B,)
        mask = (torch.arange(output.size(1), device=output.device)
                .unsqueeze(0) < lengths.unsqueeze(1))                # (B, T_padded)
        masked = output * mask.unsqueeze(2).float()
        return masked.sum(dim=1) / lengths.unsqueeze(1).float()       # (B, H)
```

---

## Loss Function

```python
criterion = nn.CrossEntropyLoss(
    weight=class_weights,    # optional: (num_classes,) tensor for imbalance correction
    label_smoothing=0.1
)

loss = criterion(logits, labels)
# logits: (B, num_classes) — raw, no softmax
# labels: (B,)             — integer class indices
```

### Class Weights (for imbalanced datasets)

If clip counts per word vary significantly, compute inverse-frequency weights:

```python
samples_per_class = torch.tensor([count_per_class], dtype=torch.float)
class_weights = samples_per_class.sum() / (num_classes * samples_per_class)
class_weights = class_weights / class_weights.sum() * num_classes   # normalize
```

Pass `class_weights.to(device)` to `CrossEntropyLoss(weight=...)`.

---

## Training Configuration

### Optimizer

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=1e-4
)
```

### Learning Rate Scheduler

```python
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='max',         # monitor val top-1 accuracy
    factor=0.5,
    patience=5,
    min_lr=1e-6
)
# Call after each epoch: scheduler.step(val_top1_accuracy)
```

### Training Loop (per epoch)

```python
model.train()
for lips, landmarks, labels, lengths in train_loader:
    lips, landmarks, labels, lengths = (
        lips.to(device), landmarks.to(device),
        labels.to(device), lengths.to(device)
    )
    optimizer.zero_grad()
    logits = model(lips, landmarks, lengths)
    loss = criterion(logits, labels)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
    optimizer.step()
```

Gradient clipping (`max_norm=5.0`) is important for RNNs to prevent exploding gradients.

---

## Data Augmentation

Apply augmentation only during training, not validation or test.

### On the lips tensor (per-clip, applied inside `__getitem__`)

```python
# 1. Horizontal flip (50% probability)
#    Valid because lip movements are approximately symmetric
if random.random() < 0.5:
    lips = lips.flip(dims=[-1])          # flip width dimension
    # Also flip landmarks: mirror x coordinate
    landmarks[..., 0] = 1.0 - landmarks[..., 0]

# 2. Temporal jitter — randomly drop up to 2 frames from start or end
#    Simulates slightly different word boundary extraction
drop = random.randint(0, 2)
if drop > 0 and T > drop + MIN_FRAMES:
    side = random.choice(['start', 'end'])
    if side == 'start':
        lips = lips[drop:]
        landmarks = landmarks[drop:]
    else:
        lips = lips[:-drop]
        landmarks = landmarks[:-drop]

# 3. Pixel noise — small gaussian noise on lip frames
lips = lips + torch.randn_like(lips) * 0.02
lips = lips.clamp(0.0, 1.0)
```

---

## Train / Validation / Test Split

- Split at the **clip level**, not the word level.
- Recommended: 70% train / 15% validation / 15% test.
- Use stratified splitting so each word class has proportional representation in all splits.
- Save the split indices (or file paths) to disk for reproducibility.

```python
from sklearn.model_selection import train_test_split

train_idx, temp_idx = train_test_split(
    range(len(dataset)), test_size=0.30,
    stratify=dataset.labels, random_state=42
)
val_idx, test_idx = train_test_split(
    temp_idx, test_size=0.50,
    stratify=[dataset.labels[i] for i in temp_idx], random_state=42
)
```

---

## DataLoader Configuration

```python
train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=4,
    pin_memory=True,
    drop_last=True       # drop last incomplete batch to avoid batch-size-1 with BatchNorm
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False,
    collate_fn=collate_fn,
    num_workers=4,
    pin_memory=True
)
```

---

## Evaluation Metrics

```python
def topk_accuracy(logits, labels, k):
    _, topk_preds = logits.topk(k, dim=1)
    correct = topk_preds.eq(labels.unsqueeze(1).expand_as(topk_preds))
    return correct.any(dim=1).float().mean().item()

# During validation loop:
top1 = topk_accuracy(logits, labels, k=1)
top5 = topk_accuracy(logits, labels, k=5)
```

Also compute and log a **confusion matrix** at the end of each validation epoch to identify
which word pairs the model confuses most.

---

## Checkpoint Saving

Save the following together in each checkpoint:

```python
checkpoint = {
    'epoch':         epoch,
    'model_state':   model.state_dict(),
    'optimizer_state': optimizer.state_dict(),
    'scheduler_state': scheduler.state_dict(),
    'word_to_idx':   word_to_idx,     # CRITICAL: needed for inference
    'num_landmarks': num_landmarks,
    'num_classes':   num_classes,
    'val_top1':      val_top1,
}
torch.save(checkpoint, f'checkpoint_epoch{epoch:03d}_top1{val_top1:.4f}.pt')
```

Save the best checkpoint (highest val top-1) separately as `best_model.pt`.

---

## Hyperparameter Summary

| Hyperparameter        | Value         |
|-----------------------|---------------|
| MAX_FRAMES            | 75            |
| MIN_FRAMES            | 4             |
| Batch size            | 16            |
| Learning rate         | 1e-3          |
| Weight decay          | 1e-4          |
| LR scheduler patience | 5 epochs      |
| BiGRU hidden size     | 256           |
| BiGRU layers          | 2             |
| BiGRU dropout         | 0.3           |
| Landmark GRU hidden   | 64            |
| Fusion dropout        | 0.4           |
| Label smoothing       | 0.1           |
| Gradient clip norm    | 5.0           |
| CNN Block 1 channels  | 32            |
| CNN Block 2 channels  | 64            |
| CNN Block 3 channels  | 96            |

---

## Implementation Notes for the LLM

1. The `lengths` tensor must be passed through the entire forward pass — both the lips GRU and
   the landmark GRU use the same `lengths` since both tensors come from the same clip.

2. `pack_padded_sequence` requires `enforce_sorted=False` because batches are not sorted by
   length when `shuffle=True` in the DataLoader.

3. The 3D CNN input must be permuted from `(B, T, C, H, W)` to `(B, C, T, H, W)` before
   passing to `nn.Conv3d`, and permuted back afterward.

4. `drop_last=True` on the training DataLoader prevents a batch of size 1 from reaching
   `BatchNorm3d`, which would crash (BatchNorm requires batch size > 1).

5. During validation and test, wrap inference in `torch.no_grad()` and set `model.eval()` to
   disable dropout and use BatchNorm running statistics.

6. The `num_landmarks` value (N) must be determined from the actual dataset at construction
   time and passed to the model constructor. Do not hardcode it.

7. All random seeds should be fixed at the start of the training script:
   ```python
   torch.manual_seed(42)
   torch.cuda.manual_seed_all(42)
   random.seed(42)
   np.random.seed(42)
   torch.backends.cudnn.deterministic = True
   ```
