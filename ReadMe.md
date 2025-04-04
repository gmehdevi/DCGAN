# MultiGAN

## Overview
MultiGAN is a flexible and modular framework designed to facilitate training and image generation using various Generative Adversarial Network (GAN) architectures. Users can combine custom generators, discriminators, and loss functions, enabling extensive experimentation and fine-tuning.

## Usage

### Training
To train, or resume the training of a GAN model, use the following commands:

```bash
python main.py train --config path_to_config.ini --model_path path_to_save_model.pth
```

```bash
python main.py train --config path_to_config.ini --load_checkpoint path_to_saved_model.pth
```

- `--config`: (Required) Path to the `.ini` configuration file specifying hyperparameters and settings.
- `--model_path`: (Optional) Path to save the trained model. If omitted, the model is saved with a timestamp.

Example `.ini` configuration file (`config.ini`):

```ini
[params]
dataroot = /path/to/dataset
workers = 6
batch_size = 64
image_size = 256
nc = 3
nz = 100
ngf = 64
ndf = 64
num_epochs = 100
lr_G = 0.0002
lr_D = 0.0002
beta1 = 0.5
beta2 = 0.999
disc_iters = 1
label_noise = 0
use_wandb = False
```

### Generation
Generate new images using a trained GAN:

```bash
python main.py generate --model_path path_to_trained_model.pth --image_path ./output_images --num_images 64
```

- `--model_path`: (Required) Path to the saved trained model (`.pth` file).
- `--image_path`: (Optional) Directory to save generated images. If omitted, a dialog will prompt you to choose a directory.
- `--num_images`: (Optional) Number of images to generate. Default is 64.

## Customizing GAN Architecture
You can customize your GAN by editing the imports in `main.py`. Select the desired generator and discriminator from the provided implementations:

```python
# Example usage
from Generators import StyleGAN2Generator as Generator
from Discriminators import StyleGAN2Discriminator as Discriminator
```

## Loss Functions
Loss functions can be customized similarly in `main.py`:

```python
from LossFunctions import LossWrapper, DiscriminatorLoss, GeneratorLoss

D_loss_fn = LossWrapper([DiscriminatorLoss(nn.BCELoss())], [1.0])
G_loss_fn = LossWrapper([GeneratorLoss(nn.BCELoss())], [1.0])
```

Advanced loss configurations such as Wasserstein GAN with gradient penalty (WGAN-GP) and Relativistic Average Least Squares GAN (RaLSGAN) are also supported.

## Additional Options
- Plot utilities for previewing generated images and training metrics.
- Learning rate schedulers (`plateau`, `cyclic`).
- Training checkpoints and metrics tracking.


Install dependencies:
```bash
pip install -r requirements.txt
```


