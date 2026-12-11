# Project 5 — Measured Results

Mode: **QUICK / smoke test** (quick runs are NOT final experiment results).
Dataset: Google Quick, Draw!, selected categories: apple, crown, umbrella, snail, tree.
Selected images: 1,760; training images: 1,280.
Epochs requested: 2; latent dimension: 64.
Both models use the same data, architecture, generator learning rate and seed.
Only discriminator learning rate is varied.

| Configuration | G LR | D LR | Final D loss | Final G loss | Pixel std |
|---|---:|---:|---:|---:|---:|
| balanced | 0.0002 | 0.0002 | 0.3769 | 0.1754 | 0.0173 |
| faster_discriminator | 0.0002 | 0.001 | 0.0111 | 0.0168 | 0.0148 |

## Interpretation guidance
- D loss is the SUM of BCE(real=1) and BCE(fake=0). Around 1.386 is not proof of quality.
- G loss is non-saturating BCE(fake target=1).
- Pixel standard deviation is only a weak diversity indicator; random noise also scores high.
- Inspect the saved epoch grids and fresh samples for realism, variety, and mode collapse.
- Do not assert which configuration is better until reviewing the actual generated figures.
- There is no AE/VAE reconstruction MSE here: unconditional GANs generate images from noise.
- Validation and test partitions are kept disjoint for auditing/future extensions; GAN training uses training images only.
