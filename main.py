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
from DCGAN import DCGAN, GeneratorLoss, LossWrapper, DiscriminatorLoss, MaskLoss, ImageLevelLoss, WassersteinDisc, WassersteinGen, GradientPenalty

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
# dataroot = "/home/pheuw/SpaceTrees/snimky_patch_256_v8_hm_prekryv_05_png"

# workers = 6

# batch_size = 16

# image_size = 256

# nc = 3

# nz = 50

# ngf = 64

# ndf = 8

# num_epochs = 15

# lr = 0.0001

if __name__ == '__main__':

    manualSeed = 999
    #manualSeed = random.randint(1, 10000) # use if you want new results
    print("Random Seed: ", manualSeed)
    random.seed(manualSeed)
    torch.manual_seed(manualSeed)
    torch.use_deterministic_algorithms(False)

    torch.cuda.empty_cache()

    parser = argparse.ArgumentParser("DCGAN")
    parser.add_argument("mode", type=str, help="train or generate")
    parser.add_argument("-p","--plot_history", action="store_true", help="plot training history")
    parser.add_argument("-m","--model_path", type=str, help="path to save or load model")
    parser.add_argument("-o","--image_path", type=str, help="path to save generated images")
    parser.add_argument("-n","--num_images", type=int, default=64, help="number of images to generate")
    parser.add_argument("-l","--load_params", type=str, help="load model parameters")

    args = parser.parse_args()

    if args.load_params:
        config = ConfigParser()
        config.read(args.load_params)
        dataroot = config.get('params', 'dataroot')
        workers = config.getint('params', 'workers')
        batch_size = config.getint('params', 'batch_size')
        image_size = config.getint('params', 'image_size')
        nc = config.getint('params', 'nc')
        nz = config.getint('params', 'nz')
        ngf = config.getint('params', 'ngf')
        ndf = config.getint('params', 'ndf')
        num_epochs = config.getint('params', 'num_epochs')
        lr = config.getfloat('params', 'lr')

    dataset =   TiffDataset(root=dataroot,
                                transform=transforms.Compose([
                                transforms.Resize(image_size),
                                transforms.CenterCrop(image_size),
                                transforms.Normalize([0.5]*nc, [0.5]*nc),
                            ]))

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                            shuffle=True, num_workers=workers, pin_memory=True)



    # Current configuration for WGAN-GP
    # If want to try MaskLoss, instantiate it in ImageLevelLoss for the generator
    
    # Discriminator loss functions
    D_loss_fn = LossWrapper([WassersteinDisc(), GradientPenalty()], [1.0, 1.0])

    # Generator loss functions
    G_loss_fn = LossWrapper([WassersteinGen()], [1.0])
    
    dcgan = DCGAN(dataset, dataloader,
                  image_size, nz, ngf, ndf, nc, lr,
                  G_loss_fn, D_loss_fn)

    if args.mode == "train":
        # Making sure the images are being correctly loaded
        images = next(iter(dataloader))
        if nc == 4:
            plot = visualize_tif_4_channel(images, int(np.floor(np.sqrt(len(images)))))
        elif nc == 7:
            plot = visualize_tif_7_channel(images, int(np.floor(np.sqrt(len(images)))))
        plot.savefig("training_sample.png")
      
        dcgan.train(num_epochs, label_noise=0.05)
        if args.model_path:
            dcgan.save(args.model_path)
        if args.plot_history:
            dcgan.plot_history()
            dcgan.plot_disc_probs()
    elif args.mode == "generate":
        if args.model_path:
            dcgan.load(args.model_path)
        else:
            print("Model path not provided")
            exit()
        if args.image_path == None or not os.path.exists(args.image_path):
            args.image_path = askdirectory(title='Select Folder')
            print(args.image_path)
        if not isinstance(args.image_path, str) or not os.path.exists(args.image_path):
            args.image_path = os.path.join(os.getcwd(), 'generated_images')
        images = dcgan.generate(args.num_images)
        os.makedirs(args.image_path, exist_ok=True)
        for i in range(args.num_images):
            save_img(images[i], f"{args.image_path}/img_{i}.{dataset.extension}")
