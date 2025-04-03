# MultiGAN

## **Overview**
This repository provides a flexible framework for training and generating images using various GAN architectures. The main model, **MultiGAN**, allows you to combine different generators, discriminators, and loss functions from `Generators.py` and `Discriminators.py` to build custom GAN architectures. For optimized performance, standalone models like **SAGAN** and **WSAGANGP** are available via the `--model_type` flag.

**Training Command:**
```bash
python main.py train --model_type [model_type] --config [config] --model_path [model_path]
```

**Generation Command:**
```bash
python main.py generate --model_type [model_type] --config [config] --model_path [model_path] --image_path ./generated_images --num_images 64
```

**Configuration in `main.py`:**
```python
from LossFunctions import DiscriminatorLoss, GeneratorLoss, LossWrapper

# Set Loss Functions
D_loss_fn = LossWrapper([DiscriminatorLoss(nn.BCELoss())], [1.0])
G_loss_fn = LossWrapper([GeneratorLoss(nn.BCELoss())], [1.0])

# Initialize MultiGAN
model = MultiGAN(
    dataset, dataloader,
    image_size, nz, ngf, ndf, nc, lr_G, lr_D,
    G_loss_fn, D_loss_fn,
    beta1=0.9, beta2=0.99
)
model.train(num_epochs)
```


**Configuration in `MultiGAN.py`:**
```python
from Generators import UpsampleGenerator as Generator
from Discriminators import Discriminator as Discriminator

class MultiGAN():
    ...
    self.generator = Generator(image_size, nz, ngf, nc).to(self.device)
    self.discriminator = Discriminator(image_size, ndf, nc).to(self.device)
```
