from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def save_grid(images, path, title='', ncols=8):
    images = np.asarray(images)
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.15, nrows * 1.25))
    for i, ax in enumerate(np.ravel(axes)):
        ax.axis('off')
        if i < n:
            ax.imshow(images[i].reshape(28, 28), cmap='gray', vmin=0, vmax=1)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def plot_losses(histories, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, history in histories.items():
        epochs = np.arange(1, len(history['d_loss']) + 1)
        axes[0].plot(epochs, history['d_loss'], label=name)
        axes[1].plot(epochs, history['g_loss'], label=name)
    for ax, title in zip(axes, ['Discriminator BCE (real + fake)', 'Generator BCE']):
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_scores(histories, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, history in histories.items():
        epochs = np.arange(1, len(history['real_score']) + 1)
        axes[0].plot(epochs, history['real_score'], label=name)
        axes[1].plot(epochs, history['fake_score'], label=name)
    for ax, title in zip(axes, ['D score on real images', 'D score on fake images']):
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Mean sigmoid(logit)')
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def diversity_statistics(images):
    x = np.asarray(images, dtype=np.float32).reshape(len(images), -1)
    return {
        'mean_pixel_standard_deviation_across_samples': float(np.std(x, axis=0).mean()),
        'mean_pairwise_absolute_pixel_difference': float(np.abs(x[:, None] - x[None, :]).mean()),
    } #mean absolute pixel difference between image pairs
