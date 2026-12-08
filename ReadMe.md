# MultiGAN — GAN Experimentation Framework

A PyTorch framework for experimenting with satellite image generation through interchangeable generators, discriminators, loss functions and training settings.

The framework was used to augment a limited bark beetle training dataset. Mixing generated and original data in suitable proportions reduced manual mask labelling time and improved the recognition model's generalisation.

![GAN augmentation workflow: original satellite imagery trains configurable GANs, generated samples are inspected, and selected synthetic examples supplement data for a separate bark beetle recognition model.](docs/images/overview.svg)

*Illustrative workflow; the recognition model is a downstream use of the generated data.*

## What it provides

- Separate architecture, loss and training modules for comparing configurations.
- TIFF and PNG dataset loading, including multichannel imagery.
- Dataset preparation helpers for combining imagery with mask channels.
- Training checkpoints, loss histories, discriminator statistics and generated sample grids.
- Image generation from a saved model.

![Saved training sample](training_sample.png)

## Setup

Run commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The current command-line entry point calls `torch.cuda.init()` before processing its arguments, so it requires a working CUDA-enabled PyTorch environment. Python also needs Tkinter support for the optional output-directory dialog.

Datasets and trained checkpoints are supplied separately.

## Configure an experiment

Edit [`config.ini`](config.ini) to set `dataroot`, image size, channel count, latent size, batch size, learning rates and training duration. The channel count must match the input data.

Select the generator, discriminator and loss combination in [`main.py`](main.py). These choices are made in code; the INI file controls their numeric parameters. The last active assignment wins when several example configurations are uncommented.

Keep the discriminator output activation consistent with the chosen loss. The entry point currently selects the attention/residual architecture pair and binary cross-entropy losses.

## Train or resume

```bash
python main.py train \
  --config config.ini \
  --model_path model.pth \
  --plot_history
```

```bash
python main.py train \
  --config config.ini \
  --load_checkpoint model.pth \
  --model_path continued_model.pth
```

Checkpoints contain generator and discriminator weights, optimiser states, training history and model parameters. Use the same architecture and compatible dimensions when loading a checkpoint.

## Generate images

```bash
mkdir -p generated_images
python main.py generate \
  --config config.ini \
  --model_path model.pth \
  --image_path generated_images \
  --num_images 64
```

The current CLI still loads the configured dataset in generation mode, and uses its extension when saving generated images. Supplying an existing output directory avoids the directory-selection dialog.

**Current export limitation:** the TIFF branch in `Dataset.save_img` refers to an undefined `tiff` name; `.tiff` output is not handled by that function either. PNG has an implemented save path. TIFF export needs correcting before that workflow can be reproduced.

## Code map

| Module | Purpose |
|---|---|
| `Generators.py`, `Discriminators.py`, `Layers.py` | Network components |
| `LossFunctions.py` | Loss terms and weighted composition |
| `MultiGAN.py` | Training, checkpoints and generation |
| `Dataset.py` | Image loading, augmentation and visualisation |
| `CreateDatasets.py` | Image/mask dataset preparation helpers |
| `utils.py` | Monitoring and plotting utilities |

The implementation builds on the [PyTorch DCGAN tutorial](https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html), acknowledged in `MultiGAN.py`.
