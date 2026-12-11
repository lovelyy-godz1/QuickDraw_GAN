# QuickDraw_GAN

An unconditional Generative Adversarial Network (GAN) experiment on a selected subset of the Google Quick, Draw! bitmap dataset.

The project compares two training configurations that use the same generator, data, architecture, seed, and generator learning rate. The only changed hyperparameter is the discriminator learning rate.

## Experiment overview

- Dataset: Google Quick, Draw! bitmap images.
- Classes: `apple`, `crown`, `umbrella`, `snail`, and `tree`.
- Selected images: 150,000 total.
- Training split: 120,000 images; validation and test splits are kept separate for auditing.
- Latent vector size: 64.
- Full experiment: 20 epochs.
- Compared configurations: balanced learning rates and a faster discriminator.

The full measured report is available at [`results/full/REPORT_RESULTS.md`](results/full/REPORT_RESULTS.md).

## Results and visualizations

The repository includes the generated figures and saved model weights for both configurations:

- [Real dataset samples](results/full/01_real_dataset_samples.png)
- [GAN loss comparison](results/full/02_gan_loss_comparison.png)
- [Discriminator score comparison](results/full/03_discriminator_score_comparison.png)
- [Balanced final samples](results/full/balanced/final_fresh_samples.png)
- [Faster-discriminator final samples](results/full/faster_discriminator/final_fresh_samples.png)
- Epoch-by-epoch sample grids from epoch 1 through epoch 20.

The report compares the final discriminator loss, generator loss, and pixel standard deviation. These metrics are interpreted together with the actual generated images; loss values alone do not prove image quality or prevent mode collapse.

## Project structure

```text
.
├── data/raw/                  # Five QuickDraw .npy files, tracked with Git LFS
├── results/full/              # Final experiment: plots, metrics, reports, and weights
├── results/quick/             # Two-epoch smoke-test outputs
├── dataset.py                 # Downloading, sampling, splitting, and manifest creation
├── models.py                  # Generator, discriminator, and GAN model definitions
├── visualization.py            # Additional visualization helpers
├── main.py                    # Training and evaluation entry point
├── requirements.txt
└── README.md
```

## How to run

Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run a short smoke test:

```bash
python main.py --quick
```

Run the full 150,000-image experiment:

```bash
python main.py
```

The script creates or refreshes `results/quick/` for the smoke test and `results/full/` for the final experiment. It saves epoch sample grids, final generated samples, model weights, training histories, metrics, and a Markdown report.

## Dataset handling

If a raw class file is missing, `dataset.py` downloads it from the official Google QuickDraw bitmap storage URL. The five raw `.npy` files are included in this repository and tracked with Git LFS. The dataset manifest records the selected categories, split sizes, and random seed.

## Important interpretation notes

- This is an unconditional GAN: images are generated from random noise, not reconstructed from input images.
- Generator and discriminator losses should not be judged in isolation.
- A discriminator loss near the theoretical balanced BCE reference does not by itself prove realistic samples.
- Pixel standard deviation is only a weak diversity indicator; the saved sample grids are essential for evaluating realism, variety, and mode collapse.
