from pathlib import Path
from urllib.parse import quote
from urllib.request import urlretrieve
import json
import numpy as np

CLASSES = ('apple', 'crown', 'umbrella', 'snail', 'tree')
BASE_URL = 'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/'


def load_category(category: str, raw_dir: Path):
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f'{category}.npy'
    if not path.exists():
        url = BASE_URL + quote(category, safe='') + '.npy'
        print(f'Downloading {category}: {url}', flush=True)
        try:
            urlretrieve(url, path)
        except Exception:
            path.unlink(missing_ok=True)
            raise
    data = np.load(path, mmap_mode='r', allow_pickle=False)
    if data.ndim != 2 or data.shape[1] != 784:
        raise ValueError(f'Unexpected shape for {category}: {data.shape}')
    return data


def prepare_dataset(raw_dir, results_dir, train_per_class=24000,
                    val_per_class=3000, test_per_class=3000, seed=2026):

    raw_dir, results_dir = Path(raw_dir), Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    sizes = [train_per_class, val_per_class, test_per_class]
    selected_total = sum(sizes)
    xs = [[], [], []]
    ys = [[], [], []]
    categories = []
    for class_id, category in enumerate(CLASSES):
        full = load_category(category, raw_dir)
        if len(full) < selected_total:
            raise ValueError(f'{category} has only {len(full)} entries; need {selected_total}')
        ids = rng.choice(len(full), size=selected_total, replace=False)
        splits = np.split(ids, np.cumsum(sizes)[:-1])
        for part, indices in enumerate(splits):
            images = np.asarray(full[indices], dtype=np.float32)
            images = images.reshape(-1, 28, 28, 1) / 255.0
            xs[part].append(images)
            ys[part].append(np.full(len(images), class_id, dtype=np.int32))
        print(f'{category:<10} original={len(full):,}, selected={selected_total:,}', flush=True)
        categories.append({'name': category, 'original_count': int(len(full)),
                           'selected_count': selected_total,
                           'train': train_per_class, 'validation': val_per_class,
                           'test': test_per_class})
    output = []
    for x_parts, y_parts in zip(xs, ys):
        images = np.concatenate(x_parts)
        labels = np.concatenate(y_parts)
        ordering = rng.permutation(len(labels))
        output.extend((images[ordering], labels[ordering]))
    manifest = {'source': BASE_URL, 'categories': categories, 'seed': seed,
                'train_count': len(output[0]), 'validation_count': len(output[2]),
                'test_count': len(output[4]), 'selected_total': sum(len(output[i]) for i in [0,2,4]),
                'pixel_range': '[0,1]', 'image_shape': [28, 28, 1],
                'sampling': 'per-category random choice without replacement; disjoint splits'}
    (results_dir / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return (*output, manifest)
