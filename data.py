import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
import os

IMAGE_SIZE = 32
NUM_CLASSES = 5

TASK_NAMES = {"shape": "Shape", "texture": "Texture", "pattern": "Pattern"}
CLASS_NAMES = {
    "shape": ["Circle", "Square", "Triangle", "Cross", "Star"],
    "texture": ["Stripes", "Dots", "Checker", "Waves", "Diamond"],
    "pattern": ["Symmetric", "Rotation", "Mirror", "Gradient", "Edge"],
}

def _draw_shape(img, label):
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    r = min(h, w) // 3
    if label == 0:
        cv2.circle(img, (cx, cy), r, 255, -1)
    elif label == 1:
        x1, y1 = cx - r, cy - r
        x2, y2 = cx + r, cy + r
        cv2.rectangle(img, (x1, y1), (x2, y2), 255, -1)
    elif label == 2:
        pts = np.array([[cx, cy - r], [cx - r, cy + r], [cx + r, cy + r]], dtype=np.int32)
        cv2.fillPoly(img, [pts], 255)
    elif label == 3:
        t = r // 2
        cv2.rectangle(img, (cx - t, cy - r), (cx + t, cy + r), 255, -1)
        cv2.rectangle(img, (cx - r, cy - t), (cx + r, cy + t), 255, -1)
    elif label == 4:
        pts = []
        for i in range(5):
            angle = -np.pi / 2 + i * 2 * np.pi / 5
            pts.append([int(cx + r * np.cos(angle)), int(cy + r * np.sin(angle))])
            angle += np.pi / 5
            pts.append([int(cx + r // 2 * np.cos(angle)), int(cy + r // 2 * np.sin(angle))])
        cv2.fillPoly(img, [np.array(pts, dtype=np.int32)], 255)

def _draw_texture(img, label):
    h, w = img.shape[:2]
    if label == 0:
        for y in range(0, h, 4):
            cv2.rectangle(img, (0, y), (w, y + 2), 255, -1)
    elif label == 1:
        for y in range(4, h, 6):
            for x in range(4, w, 6):
                cv2.circle(img, (x, y), 2, 255, -1)
    elif label == 2:
        for y in range(0, h, 4):
            for x in range(0, w, 4):
                if (x // 4 + y // 4) % 2 == 0:
                    cv2.rectangle(img, (x, y), (x + 4, y + 4), 255, -1)
    elif label == 3:
        cx, cy = w // 2, h // 2
        for x in range(w):
            y = int(cy + 8 * np.sin(x * 2 * np.pi / 16))
            cv2.circle(img, (x, y), 1, 255, -1)
    elif label == 4:
        cx, cy = w // 2, h // 2
        pts = np.array([[cx, 0], [w, cy], [cx, h], [0, cy]], dtype=np.int32)
        cv2.fillPoly(img, [pts], 255)

def _draw_pattern(img, label):
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    if label == 0:
        for x in range(w // 2 - 8, w // 2 + 8, 4):
            cv2.rectangle(img, (x, 4), (x + 2, h - 4), 255, -1)
    elif label == 1:
        r = min(h, w) // 3
        for i in range(4):
            cv2.ellipse(img, (cx, cy), (r, r // 2), 0, i * 90, i * 90 + 60, 255, 2)
    elif label == 2:
        for y in range(h):
            for x in range(w // 2):
                val = 255 if (x + y) % 4 < 2 else 0
                img[y, x] = val
                img[y, w - 1 - x] = val
    elif label == 3:
        for x in range(w):
            val = int(255 * x / w)
            cv2.line(img, (x, 0), (x, h), val, 1)
    elif label == 4:
        cv2.rectangle(img, (4, 4), (w - 4, h - 4), 255, 1)
        cv2.line(img, (4, 4), (w - 4, h - 4), 255, 1)
        cv2.line(img, (w - 4, 4), (4, h - 4), 255, 1)

DRAW_FN = {"shape": _draw_shape, "texture": _draw_texture, "pattern": _draw_pattern}

class SyntheticDataset(Dataset):
    def __init__(self, task_key, num_samples=2000, augment=False):
        self.task_key = task_key
        self.draw_fn = DRAW_FN[task_key]
        self.num_samples = num_samples
        self.augment = augment
        self.classes = CLASS_NAMES[task_key]
        self.data = []
        self._generate()

    def _generate(self):
        rng = np.random.RandomState(42)
        for i in range(self.num_samples):
            label = i % NUM_CLASSES
            img = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
            self.draw_fn(img, label)
            if self.augment:
                noise = rng.randn(IMAGE_SIZE, IMAGE_SIZE) * 8
                img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
                dx, dy = rng.randint(-2, 3), rng.randint(-2, 3)
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                img = cv2.warpAffine(img, M, (IMAGE_SIZE, IMAGE_SIZE))
            self.data.append((img, label))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img, label = self.data[idx]
        img_t = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        return img_t, label

def get_dataloaders(task_key, batch_size=64):
    dataset = SyntheticDataset(task_key, num_samples=2000, augment=True)
    val_dataset = SyntheticDataset(task_key, num_samples=500, augment=False)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, CLASS_NAMES[task_key]

def visualize_task_samples(task_key, save_path):
    draw_fn = DRAW_FN[task_key]
    class_names = CLASS_NAMES[task_key]
    rows = []
    for label in range(NUM_CLASSES):
        row = []
        for _ in range(3):
            img = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
            draw_fn(img, label)
            row.append(img)
        rows.append(np.hstack(row))
    grid = np.vstack(rows)
    grid_big = cv2.resize(grid, (grid.shape[1] * 4, grid.shape[0] * 4), interpolation=cv2.INTER_NEAREST)
    grid_color = cv2.cvtColor(grid_big, cv2.COLOR_GRAY2BGR)
    for i, name in enumerate(class_names):
        y = i * 12 * 4 + 15
        cv2.putText(grid_color, name, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    cv2.imwrite(save_path, grid_color)
    return save_path
