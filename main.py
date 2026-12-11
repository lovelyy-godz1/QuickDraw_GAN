import argparse
import csv
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
tf.config.optimizer.set_experimental_options({
    "remapping": False
})

from dataset import CLASSES, prepare_dataset
from models import build_generator, build_discriminator, GAN
from visualization import save_grid, plot_losses, plot_scores, diversity_statistics

SEED = 2026
LATENT_DIM = 64
BATCH_SIZE = 128
EPOCHS = 20
TRAIN_PER_CLASS = 24000
VAL_PER_CLASS = 3000
TEST_PER_CLASS = 3000

CONFIGS = {
    'balanced': {'g_lr': 2e-4, 'd_lr': 2e-4},
    'faster_discriminator': {'g_lr': 2e-4, 'd_lr': 1e-3},
}
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
RAW_DIR = ROOT / 'data' / 'raw'


class SampleCallback(keras.callbacks.Callback):
    def __init__(self, fixed_noise, output_dir):
        super().__init__()
        self.fixed_noise = tf.convert_to_tensor(fixed_noise, dtype=tf.float32)
        self.output_dir = output_dir

    def on_epoch_end(self, epoch, logs=None):
        # Same latent vectors every epoch reveal actual evolution.
        samples = self.model.generator(self.fixed_noise, training=False).numpy()
        save_grid(samples, self.output_dir / f'epoch_{epoch + 1:02d}.png',
                  f'Generated images — epoch {epoch + 1}')


def make_dataset(images, batch_size, seed):
    ds = tf.data.Dataset.from_tensor_slices(images)
    ds = ds.shuffle(min(len(images), 20000), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def train_configuration(name, settings, train_images, fixed_noise, epochs, batch_size, seed):
    # Reset initial weights to make the experiment more controlled.
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    generator = build_generator(LATENT_DIM)
    discriminator = build_discriminator()
    gan = GAN(generator, discriminator, LATENT_DIM)
    gan.compile(
        g_optimizer=keras.optimizers.Adam(settings['g_lr'], beta_1=0.5),
        d_optimizer=keras.optimizers.Adam(settings['d_lr'], beta_1=0.5),
    )
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    gan.generator.summary()
    gan.discriminator.summary()
    ds = make_dataset(train_images, batch_size, seed)
    history = gan.fit(ds, epochs=epochs, callbacks=[SampleCallback(fixed_noise, out)], verbose=2)

    fixed_samples = generator(fixed_noise, training=False).numpy()

    fresh_noise = np.random.default_rng(seed + 500).normal(
        size=(64, LATENT_DIM)
    ).astype(np.float32)

    fresh_samples = generator(fresh_noise, training=False).numpy()

    save_grid(
        fixed_samples, out / 'final_fixed_samples.png', f'{name} — fixed noise')
    save_grid(
        fresh_samples, out / 'final_fresh_samples.png', f'{name} — fresh noise')
    generator.save_weights(str(out / 'generator.weights.h5'))
    discriminator.save_weights(str(out / 'discriminator.weights.h5'))
    metrics = {key: [float(v) for v in values] for key, values in history.history.items()}
    (out / 'training_history.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    return metrics, diversity_statistics(fresh_samples)



def main():
    global RESULTS
    parser = argparse.ArgumentParser(description='GAN stability experiment: Quick, Draw! 5 categories')
    parser.add_argument('--quick', action='store_true', help='Smoke-test both configurations, not final results')
    args = parser.parse_args()
    keras.utils.set_random_seed(SEED)
    results_dir = RESULTS / ('quick' if args.quick else 'full')
    RESULTS = results_dir
    RESULTS.mkdir(parents=True, exist_ok=True)
    train_per = 256 if args.quick else TRAIN_PER_CLASS
    val_per = 48 if args.quick else VAL_PER_CLASS
    test_per = 48 if args.quick else TEST_PER_CLASS
    epochs = 2 if args.quick else EPOCHS
    bs = 32 if args.quick else BATCH_SIZE
    x_train, y_train, x_val, y_val, x_test, y_test, manifest = prepare_dataset(
        RAW_DIR, RESULTS, train_per_class=train_per, val_per_class=val_per,
        test_per_class=test_per, seed=SEED)
    print('Shapes:', x_train.shape, x_val.shape, x_test.shape, flush=True)

    rng = np.random.default_rng(SEED + 99)
    sample_ids = np.concatenate([np.flatnonzero(y_train == i)[:8] for i in range(len(CLASSES))])
    save_grid(x_train[sample_ids], RESULTS / '01_real_dataset_samples.png',
              'Real Quick, Draw! — apple, crown, umbrella, snail, tree')
    fixed_noise = rng.normal(size=(64, LATENT_DIM)).astype(np.float32)

    histories, summary_rows = {}, []
    for name, settings in CONFIGS.items():
        print(f'\n===== Training {name}: {settings} =====', flush=True)
        history, diversity = train_configuration(name, settings, x_train, fixed_noise,
                                                 epochs, bs, SEED + 777)
        histories[name] = history
        summary_rows.append({
            'configuration': name, **settings,
            'final_d_loss': history['d_loss'][-1],
            'final_g_loss': history['g_loss'][-1],
            **diversity,
        })
    plot_losses(histories, RESULTS / '02_gan_loss_comparison.png')
    plot_scores(histories, RESULTS / '03_discriminator_score_comparison.png')
    with (RESULTS / 'metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    create_report(summary_rows, manifest['selected_total'], len(x_train), epochs,
                  'QUICK / smoke test' if args.quick else 'FULL')
    print('\nDONE:', RESULTS.resolve(), flush=True)
    if args.quick:
        print('QUICK TEST ONLY: run python main.py for the full 150,000-image experiment')


if __name__ == '__main__':
    main()
