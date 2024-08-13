# -*- coding: utf-8 -*-
"""
DCGAN Tutorial
==============

**Author**: `Nathan Inkawhich <https://github.com/inkawhich>`__

"""
import argparse
import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torchvision.utils as vutils
import numpy as np
import matplotlib.pyplot as plt
import rasterio
from PIL import Image
from tkinter.filedialog import askdirectory
from configparser import ConfigParser
import tifffile as tiff

######################################################################
# Inputs
# ------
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
# -  ``ngpu`` - number of GPUs available. If this is 0, code will run in
#    CPU mode. If this number is greater than 0 it will run on that number
#    of GPUs.
#
######################################################################

# Overriden by the config file but can be used as default values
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

'''
Should be able to handle both tif and png images
'''
class TiffDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root_dir = root
        self.transform = transform
        self.image_paths = []
        self.extension = None

        for root, _, files in os.walk(root):
            for file in files:
                if file.endswith('.tif') or file.endswith('.tiff') or file.endswith('.png'):
                    self.image_paths.append((os.path.join(root, file)))

        self.extension = self.image_paths[0].split('.')[-1]
        #Optionally check if all images have the same extension ...
        
    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]

        if image_path.endswith('.tif') or image_path.endswith('.tiff'):
            image = tiff.imread(image_path)

        if image_path.endswith('.png'):
            image = Image.open(image_path)
        
        
        image = torch.tensor(np.array(image), dtype=torch.float32).permute(2, 0, 1)
        print(img_numpy.shape)

        if self.transform:
            image = self.transform(image)

        return image
    
def save_img(tensor, path):
    img_numpy = tensor.cpu().numpy()
    # Normalize the image
    img_numpy = (img_numpy - img_numpy.min()) / (img_numpy.max() - img_numpy.min()) * 255
    
    img_numpy = img_numpy.astype(np.uint8)
    # Convert back
    img_numpy = np.transpose(img_numpy, (1, 2, 0))
    
    print(f"Image dtype: {img_numpy.dtype}, min: {img_numpy.min()}, max: {img_numpy.max()}")

    print(img_numpy.shape)
    if path.endswith('.png'):
        plt.imsave(path, img_numpy)
    elif path.endswith('.tif'):
        tiff.imwrite(path, img_numpy)


class Generator(nn.Module):
    def __init__(self, image_size, nz, ngf, nc):
        super(Generator, self).__init__()

        #Inverse of 2**num_layers = image_size
        num_layers = int(np.log2(image_size)) - 3
        layers = []

        #use batch normalization and a leaky ReLU activation
        layers.append(nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False))
        layers.append(nn.BatchNorm2d(ngf * 8))
        layers.append(nn.LeakyReLU(0.2, inplace=True))

        #Half the depth and double the width and height of the previous layer.
        current_ngf = ngf * 8
        for _ in range(num_layers):
            layers.append(nn.ConvTranspose2d(current_ngf, current_ngf // 2, 4, 2, 1, bias=False))
            layers.append(nn.BatchNorm2d(current_ngf // 2))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            current_ngf = current_ngf // 2

        #Until you get the final transposed convolution layer with shape image_size x image_size x nc
        layers.append(nn.ConvTranspose2d(current_ngf, nc, 4, 2, 1, bias=False))
        layers.append(nn.Tanh())

        self.main = nn.Sequential(*layers)

    def forward(self, input):
        return self.main(input)


class Discriminator(nn.Module):
    def __init__(self, image_size, ndf, nc):
        super(Discriminator, self).__init__()

        num_layers = int(np.log2(image_size)) - 3
        layers = []

        layers.append(nn.Conv2d(nc, ndf, 4, 2, 1, bias=False))
        layers.append(nn.LeakyReLU(0.2, inplace=True))

        current_ndf = ndf
        for _ in range(num_layers):
            layers.append(nn.Conv2d(current_ndf, current_ndf * 2, 4, 2, 1, bias=False))
            layers.append(nn.BatchNorm2d(current_ndf * 2))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            current_ndf = current_ndf * 2

        layers.append(nn.Conv2d(current_ndf, 1, 4, 1, 0, bias=False))
        layers.append(nn.Sigmoid())

        self.main = nn.Sequential(*layers)

    def forward(self, input):
        return self.main(input)


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class DCGAN(nn.Module):
    def __init__(self, dataset, dataloader, image_size, nz, ngf, ndf, nc, lr):
        super(DCGAN, self).__init__()

        self.device = torch.device("cuda:0" if (torch.cuda.is_available()) else "cpu")
        self.generator = Generator( image_size, nz, ngf, nc).to(self.device)
        self.discriminator = Discriminator( image_size, ndf, nc).to(self.device)
        self.dataset = dataset
        self.dataloader = dataloader
        self.optimizerD = optim.Adam(self.discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
        self.optimizerG = optim.Adam(self.generator.parameters(), lr=lr, betas=(0.5, 0.999))
        self.criterion = nn.BCELoss()
        self.history = {'G_losses': [], 'D_losses': []}

        self.generator.apply(weights_init)
        self.discriminator.apply(weights_init)

    def train(self, num_epochs):
        for epoch in range(num_epochs):
            for i, data in enumerate(self.dataloader, 0):
                real_cpu = data
                real_cpu = real_cpu.to(self.device)
                b_size = real_cpu.size(0)
                label = torch.full((b_size,), 1., dtype=torch.float, device=self.device)

                self.discriminator.zero_grad()
                output = self.discriminator(real_cpu).view(-1)
                errD_real = self.criterion(output, label)
                errD_real.backward()
                D_x = output.mean().item()

                noise = torch.randn(b_size, nz, 1, 1, device=self.device)
                fake = self.generator(noise)
                label.fill_(0.)
                output = self.discriminator(fake.detach()).view(-1)
                errD_fake = self.criterion(output, label)
                errD_fake.backward()
                D_G_z1 = output.mean().item()
                errD = errD_real + errD_fake
                self.optimizerD.step()

                self.generator.zero_grad()
                label.fill_(1.)
                output = self.discriminator(fake).view(-1)
                errG = self.criterion(output, label)
                errG.backward()
                D_G_z2 = output.mean().item()
                self.optimizerG.step()

                if i % 50 == 0:
                    print(f'[{epoch:3}/{num_epochs:3}][{i:4}/{len(self.dataloader):4}] | '
                        f'Loss_D: {errD.item():.4f} | Loss_G: {errG.item():.4f} | '
                        f'D(x): {D_x:.4f} D(G(z)): {D_G_z1:.4f}/{D_G_z2:.4f}')

                self.history['D_losses'].append(errD.item())
                self.history['G_losses'].append(errG.item())

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path, weights_only=True))

    def generate(self, num_images):
        with torch.no_grad():
            noise = torch.randn(num_images, nz, 1, 1, device=self.device)
            gen = self.generator(noise).detach().cpu()
            return gen

    def save_epochs(self, epoch):
        with torch.no_grad():
            fixed_noise = torch.randn(32, nz, 1, 1, device=self.device)
            gen = self.generator(fixed_noise).detach().cpu()
        vutils.save_image(gen, f'images_epoch_{epoch}.png', normalize=True)


def plot_history(history):
    plt.figure(figsize=(10,5))
    plt.title("Generator and Discriminator Loss During Training")
    plt.plot(history['G_losses'],label="G")
    plt.plot(history['D_losses'],label="D")
    plt.xlabel("iterations")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()


if __name__ == '__main__':

    manualSeed = 999
    #manualSeed = random.randint(1, 10000) # use if you want new results
    print("Random Seed: ", manualSeed)
    random.seed(manualSeed)
    torch.manual_seed(manualSeed)
    torch.use_deterministic_algorithms(True)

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
                                            shuffle=True, num_workers=workers)

    dcgan = DCGAN(dataset, dataloader, image_size, nz, ngf, ndf, nc, lr)

    if args.mode == "train":
        dcgan.train(num_epochs)
        if args.model_path:
            dcgan.save(args.model_path)
        if args.plot_history:
            plot_history(dcgan.history)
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
