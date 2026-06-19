import numpy as np
import cv2
import os


def pca_2d(features):
    """Simple PCA to 2D using NumPy."""
    mean = np.mean(features, axis=0)
    centered = features - mean
    cov = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    idx = np.argsort(eigenvalues)[::-1][:2]
    components = eigenvectors[:, idx]
    return centered @ components


def plot_training_history(histories, save_path, title="Training Progress"):
    """Plot training/validation accuracy curves using OpenCV."""
    img = np.ones((500, 800, 3), dtype=np.uint8) * 35

    cv2.putText(img, title, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)

    margin_l, margin_r, margin_t, margin_b = 70, 30, 55, 50
    plot_w = 800 - margin_l - margin_r
    plot_h = 500 - margin_t - margin_b

    cv2.rectangle(img, (margin_l, margin_t), (margin_l + plot_w, margin_t + plot_h), (80, 80, 80), 1)

    max_val = 100
    max_epochs = max(
        (len(h.get("val_acc", [])) for h in histories),
        default=10
    )

    for i in range(5):
        y = margin_t + plot_h * i // 5
        val = max_val * (5 - i) // 5
        cv2.line(img, (margin_l, y), (margin_l + plot_w, y), (60, 60, 60), 1)
        cv2.putText(img, f"{val:.0f}", (5, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)

    colors = [(50, 200, 50), (50, 100, 255), (200, 150, 0), (200, 50, 200)]
    task_names = ["Shape", "Texture", "Pattern"]

    for h_idx, history in enumerate(histories):
        for key, offset, base_color in [("train_acc", 2, (0, 200, 50)), ("val_acc", -2, (200, 100, 50))]:
            values = history.get(key, [])
            if not values:
                continue
            pts = []
            for i, v in enumerate(values):
                x = margin_l + int(plot_w * i / max_epochs) if max_epochs > 0 else margin_l
                y = margin_t + plot_h - int(plot_h * v / max_val)
                pts.append((x + offset, y))

            color = tuple(min(255, c // (h_idx + 1)) for c in base_color) if h_idx > 0 else base_color
            for i in range(len(pts) - 1):
                cv2.line(img, pts[i], pts[i + 1], color, 2)

    for i in range(0, max_epochs + 1, max(1, max_epochs // 5)):
        x = margin_l + int(plot_w * i / max_epochs)
        cv2.putText(img, f"{i}", (x - 5, margin_t + plot_h + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)

    # Legend
    legend_y = margin_t + plot_h + 40
    items = [("Train (solid)", (0, 200, 50)), ("Val (solid)", (200, 100, 50))]
    for i, (lbl, clr) in enumerate(items):
        lx = margin_l + i * 160
        cv2.rectangle(img, (lx, legend_y), (lx + 15, legend_y + 10), clr, -1)
        cv2.putText(img, lbl, (lx + 18, legend_y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)

    cv2.imwrite(save_path, img)
    return save_path


def plot_transfer_matrix(results, task_keys, save_path):
    """Draw transfer matrix heatmap. results[src][tgt] = accuracy."""
    n = len(task_keys)
    cell_size = 120
    img_size = n * cell_size + 140
    img = np.ones((img_size, img_size + 40, 3), dtype=np.uint8) * 30

    cv2.putText(img, "Task Transfer Matrix", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
    cv2.putText(img, "Source -> Target", (20, img_size - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 140, 140), 1)

    all_vals = [results[s][t] for s in task_keys for t in task_keys]
    vmin, vmax = min(all_vals), max(all_vals)
    if vmax == vmin:
        vmax = vmin + 1

    for i, src in enumerate(task_keys):
        for j, tgt in enumerate(task_keys):
            x = 60 + j * cell_size
            y = 60 + i * cell_size
            val = results[src][tgt]
            norm = (val - vmin) / (vmax - vmin)
            r = int(255 * (1 - norm))
            g = int(255 * norm)
            b = 50
            color = (b, g, r)
            cv2.rectangle(img, (x, y), (x + cell_size, y + cell_size), color, -1)
            cv2.rectangle(img, (x, y), (x + cell_size, y + cell_size), (60, 60, 60), 1)

            cv2.putText(img, f"{val:.1f}%", (x + 10, y + cell_size // 2 + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    short_names = {"shape": "Shape", "texture": "Texture", "pattern": "Pattern"}
    for i, src in enumerate(task_keys):
        name = short_names.get(src, src)
        cv2.putText(img, name, (60 + i * cell_size + 10, 52),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(img, name, (15, 60 + i * cell_size + cell_size // 2 + 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cv2.imwrite(save_path, img)
    return save_path


def plot_transfer_improvement(results_scratch, results_transfer, task_keys, save_path):
    """Show improvement (transfer - scratch) for each task pair."""
    n = len(task_keys)
    cell_size = 100
    img_size = n * cell_size + 120
    img = np.ones((img_size, img_size + 40, 3), dtype=np.uint8) * 30

    cv2.putText(img, "Transfer Improvement (%)", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2)

    diffs = [results_transfer[s][t] - results_scratch[s][t] for s in task_keys for t in task_keys]
    max_abs = max(abs(d) for d in diffs) if diffs else 1

    for i, src in enumerate(task_keys):
        for j, tgt in enumerate(task_keys):
            x = 60 + j * cell_size
            y = 60 + i * cell_size
            diff = results_transfer[src][tgt] - results_scratch[src][tgt]
            norm = diff / max_abs if max_abs > 0 else 0
            if diff >= 0:
                g = int(200 * norm + 55)
                r, b = 55, 55
            else:
                r = int(200 * (-norm) + 55)
                g, b = 55, 55
            color = (b, min(g, 255), min(r, 255))
            cv2.rectangle(img, (x, y), (x + cell_size, y + cell_size), color, -1)
            cv2.rectangle(img, (x, y), (x + cell_size, y + cell_size), (60, 60, 60), 1)
            sign = "+" if diff >= 0 else ""
            cv2.putText(img, f"{sign}{diff:.1f}%", (x + 8, y + cell_size // 2 + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    short_names = {"shape": "Shape", "texture": "Texture", "pattern": "Pattern"}
    for i, src in enumerate(task_keys):
        name = short_names.get(src, src)
        cv2.putText(img, name, (60 + i * cell_size + 10, 52),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(img, name, (15, 60 + i * cell_size + cell_size // 2 + 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cv2.imwrite(save_path, img)
    return save_path


def plot_feature_tsne_separate(features_scratch, features_transfer, labels, class_names, save_path):
    """Compare feature spaces: scratch vs transfer learning."""
    if features_scratch.size == 0 or features_transfer.size == 0:
        return None
    all_feat = np.vstack([features_scratch, features_transfer])
    coords = pca_2d(all_feat)

    n = len(features_scratch)
    coords_scratch = coords[:n]
    coords_transfer = coords[n:]

    cmin = coords.min(axis=0)
    cmax = coords.max(axis=0)
    crange = cmax - cmin
    crange[crange == 0] = 1

    img_size = 800
    margin = 60
    half_w = img_size // 2 - 10
    img = np.ones((img_size, img_size, 3), dtype=np.uint8) * 30

    cv2.putText(img, "From Scratch", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    cv2.putText(img, "With Transfer", (half_w + 20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

    color_map = [(255, 80, 80), (80, 255, 80), (80, 80, 255),
                  (255, 255, 80), (255, 80, 255)]

    for coords_set, x_offset in [(coords_scratch, 0), (coords_transfer, half_w)]:
        for i in range(min(len(coords_set), len(labels))):
            x = int(x_offset + margin + (coords_set[i, 0] - cmin[0]) / crange[0] * (half_w - 2 * margin))
            y = int(margin + (coords_set[i, 1] - cmin[1]) / crange[1] * (img_size - 2 * margin))
            color = color_map[labels[i] % len(color_map)]
            cv2.circle(img, (x, y), 3, color, -1)

    # Legend
    for i, name in enumerate(class_names[:5]):
        x = 10
        y = img_size - 100 + i * 20
        cv2.rectangle(img, (x, y), (x + 12, y + 12), color_map[i], -1)
        cv2.putText(img, name, (x + 16, y + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

    cv2.imwrite(save_path, img)
    return save_path
