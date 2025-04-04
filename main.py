#!/usr/bin/env python3

import argparse
import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import numpy as np
from configparser import ConfigParser
from tkinter.filedialog import askdirectory
from Dataset import TiffDataset, save_img, visualize_tif_4_channel, visualize_tif_7_channel
from MultiGAN import MultiGAN
from LossFunctions import LossWrapper, WassersteinDisc, WassersteinGen, GradientPenalty, MaskLoss
from LossFunctions import RelLSDisc, RelLSGen, RelDisc, RelGen
from LossFunctions import DiscriminatorLoss, GeneratorLoss
from LossFunctions import NonSaturatingDiscriminatorLoss, NonSaturatingGeneratorLoss, R1Regularization
import datetime
import signal
import sys
from utils import plot_history, plot_disc_probs, preview_training_batch, check_dataloader

######################################################################
# Inputs
#
# Let’s define some inputs for the run:
#
# -  ``dataroot`` - the path to the root of the dataset folder. We will
#    talk more about the dataset in the next section.
# -  ``workers`` - the number of worker threads for loading the data with
#    the ``DataLoader``.
# -  ``batch_size`` - the batch size used in training. The DCGAN paper
#    uses a batch size of 128.
# -  ``image_size`` - the spatial size of the images used for training.
#    This implementation defaults to 64x64. If another size is desired,
#    the structures of D and G must be changed. See
#    `here <https://github.com/pytorch/examples/issues/70>`__ for more
#    details.
# -  ``nc`` - number of color channels in the input images. For color
#    images this is 3.
# -  ``nz`` - length of latent vector.
# -  ``ngf`` - relates to the depth of feature maps carried through the
#    generator.
# -  ``ndf`` - sets the depth of feature maps propagated through the
#    discriminator.
# -  ``num_epochs`` - number of training epochs to run. Training for
#    longer will probably lead to better results but will also take much
#    longer.
# -  ``lr`` - learning rate for training. As described in the DCGAN paper,
#    this number should be 0.0002.
# -  ``beta1`` - beta1 hyperparameter for Adam optimizers. As described in
#    paper, this number should be 0.5.
#
######################################################################

# Overriden by the config file but can be used as default values if the config file is not provided
dataroot = "/home/pheuw/SpaceTrees/snimky_patch_256_v8_hm_prekryv_05_png"

workers = 6

batch_size = 64

image_size = 256

nc = 3

nz = 50

ngf = 64

ndf = 8

num_epochs = 15

lr_G = 0.0001

lr_D = 0.0001

beta1 = 0.5

beta2 = 0.999

disc_iters = 1

label_noise = 0

if __name__ == '__main__':
    manualSeed = random.randint(1, 10000)

    random.seed(manualSeed)
    torch.manual_seed(manualSeed)
    # torch.use_deterministic_algorithms(False)

    torch.cuda.empty_cache()
    torch.cuda.init()
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

    parser = argparse.ArgumentParser("DCGAN")
    parser.add_argument("mode", choices=['train', 'generate'], type=str, help="train or generate")
    parser.add_argument("-p","--plot_history", action="store_true", help="plot training history")
    parser.add_argument("-m","--model_path", type=str, help="path to save or load model")
    parser.add_argument("-o","--image_path", type=str, help="path to save generated images")
    parser.add_argument("-n","--num_images", type=int, default=64, help="number of images to generate")
    parser.add_argument("-c","--config", type=str, help="load config parametres")
    parser.add_argument("-l","--load_checkpoint", type=str, help="load checkpoint from path to resume training")

    args = parser.parse_args()

    if args.config:
        config = ConfigParser()
        config.read(args.config)
        dataroot = config.get('params', 'dataroot', fallback=dataroot)
        workers = config.getint('params', 'workers', fallback=workers)
        batch_size = config.getint('params', 'batch_size', fallback=batch_size)
        image_size = config.getint('params', 'image_size', fallback=image_size)
        nc = config.getint('params', 'nc', fallback=nc)
        nz = config.getint('params', 'nz', fallback=nz)
        ngf = config.getint('params', 'ngf', fallback=ngf)
        ndf = config.getint('params', 'ndf', fallback=ndf)
        num_epochs = config.getint('params', 'num_epochs', fallback=num_epochs)
        lr_G = config.getfloat('params', 'lr_G', fallback=lr_G)
        lr_D = config.getfloat('params', 'lr_D', fallback=lr_D)
        beta1 = config.getfloat('params', 'beta1', fallback=beta1)
        beta2 = config.getfloat('params', 'beta2', fallback=beta2)
        disc_iters = config.getint('params', 'disc_iters', fallback=disc_iters)
        label_noise = config.getfloat('params', 'label_noise', fallback=label_noise)
    else:
        print("Config file not provided, using default values at top of the file")

    if (torch.cuda.is_available()): print("CUDA is available")

    print(f"Data root: {dataroot}")


    print(f'Looking for dataset in {dataroot}.')
    dataset =   TiffDataset(root=dataroot,
                                transform=transforms.Compose([
                                transforms.Resize(image_size),
                                transforms.CenterCrop(image_size),
                                transforms.Normalize([0.5]*nc, [0.5]*nc),
                            ]))

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                            shuffle=True, num_workers=workers, pin_memory=True)

    # In DCGAN class set Disc constructor use_sigmoid=False
    D_loss_fn = LossWrapper([WassersteinDisc(), GradientPenalty(lambda_gp=10)], [1.0, 1.0])
    G_loss_fn = LossWrapper([WassersteinGen()], [1.0])

    # RALSGAN-GP
    # D_loss_fn = LossWrapper([RelDisc(), GradientPenalty()], [1.0, 1.0])
    # G_loss_fn = LossWrapper([RelGen()], [1.0])

    # # BCE
    D_loss_fn = LossWrapper([DiscriminatorLoss(nn.BCELoss())], [1.0])
    G_loss_fn = LossWrapper([GeneratorLoss(nn.BCELoss())], [1.0])

    # D_loss_fn = LossWrapper(loss_functions=[NonSaturatingDiscriminatorLoss(),
    #                                         R1Regularization(lambda_r1=10.0)], weights=[1.0, 1.0])

    # G_loss_fn = LossWrapper(loss_functions=[NonSaturatingGeneratorLoss()], weights=[1.0])

    from Generators import Generator as Generator
    from Discriminators import Discriminator as Discriminator

    from Generators import UpsampleGenerator as Generator
    from Discriminators import SNDiscriminator as Discriminator

    from Generators import SNGenerator as Generator
    from Discriminators import AttnDiscriminator as Discriminator

    from Generators import ResGenerator as Generator
    from Discriminators import ResDiscriminator as Discriminator

    from Generators import AttnResGenerator as Generator
    from Discriminators import AttnResDiscriminator as Discriminator

    # from Generators import AttnResGeneratorV2 as Generator
    # from Discriminators import AttnResDiscriminatorV2 as Discriminator

    # from Generators import UpsampleResGenerator as Generator
    # from Discriminators import SNAttnDiscriminator as Discriminator

    # from Generators import StyleGAN2Generator as Generator
    # from Discriminators import StyleGAN2Discriminator as Discriminator

    # from Generators import EBigGANGenerator as Generator
    # from Discriminators import EBigGANDiscriminator as Discriminator

    # from Generators import ResUpAttnGenerator as Generator
    # from Discriminators import EBigGANDiscriminator as Discriminator

    # from Generators import StyleGAN2Generator as Generator
    # from Discriminators import StableDiscriminator as Discriminator

    model = MultiGAN(Generator, Discriminator, dataset, dataloader,
                image_size, nz, ngf, ndf, nc, lr_G, lr_D,
                G_loss_fn, D_loss_fn,
                beta1, beta2)

    if args.mode == "train":
        preview_training_batch(dataloader, nc)
        print("Saved preview images")
        if args.load_checkpoint:
            model.load(args.load_checkpoint)
        try:
            model.train(num_epochs, disc_iters, label_noise, False, 0, True, 'plateau')
        except KeyboardInterrupt:
            print("Training interrupted")
            print("Saving model")
            model.save("interrupted_model.pth")
            sys.exit(0)

        if args.model_path:
            model.save(args.model_path)
        else:
            model.save(f"{datetime.datetime.now().strftime('%m-%d_%H-%M-%S')}.pth")

        if args.plot_history:
            plot_history(model.history)
            plot_disc_probs(model.history)

    elif args.mode == "generate":
        if args.model_path:
            model.load(args.model_path)
        else:
            print("Model path not provided")
            exit()
        if args.image_path == None or not os.path.exists(args.image_path):
            args.image_path = askdirectory(title='Select Folder')
            print(args.image_path)
        if not isinstance(args.image_path, str) or not os.path.exists(args.image_path):
            args.image_path = os.path.join(os.getcwd(), 'generated_images')
        images = model.generate(args.num_images)
        os.makedirs(args.image_path, exist_ok=True)
        for i in range(args.num_images):
            save_img(images[i], f"{args.image_path}/img_{i}.{dataset.extension}")
