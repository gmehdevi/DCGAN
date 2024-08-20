# -*- coding: utf-8 -*-
"""
Based on DCGAN Tutorial by `Nathan Inkawhich <https://github.com/inkawhich>`
==============


Usefull Resources:
==================
https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html
https://github.com/soumith/ganhacks/tree/master
https://medium.com/@utk.is.here/keep-calm-and-train-a-gan-pitfalls-and-tips-on-training-generative-adversarial-networks-edd529764aa9
https://distill.pub/2016/deconv-checkerboard/
https://github.com/vdumoulin/conv_arithmetic/blob/master/README.md
...
"""
import os  # For file and directory operations
import random  # If you plan to use randomness, for example, in label flipping
import torch  # Core PyTorch library
import torch.nn as nn  # For building neural network layers
import torch.optim as optim  # For optimization algorithms like Adam
from torch.utils.data import Dataset  # For handling datasets
import torchvision.utils as vutils  # For saving and visualizing images
import numpy as np  # For numerical operations like log2
import matplotlib.pyplot as plt  # For plotting loss curves



class Generator(nn.Module):
    def __init__(self, image_size, nz, ngf, nc):
        super(Generator, self).__init__()

        #Inverse of 2**num_layers = image_size
        num_layers = int(np.log2(image_size)) - 3
        layers = []

        #use batch normalization and a leaky ReLU activation
        layers.append(nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False))
        layers.append(nn.BatchNorm2d(ngf * 8)) # try to remove
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        # layers.append(nn.AveragePool2d(2, 2))

        #Half the depth and double the width and height of the previous layer.
        current_ngf = ngf * 8
        for _ in range(num_layers):
            layers.append(nn.Upsample(scale_factor=2, mode='nearest'))
            layers.append(nn.Conv2d(current_ngf, current_ngf // 2, 3, 1, 1, bias=False))
            layers.append(nn.BatchNorm2d(current_ngf // 2))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            current_ngf = current_ngf // 2

        # Final layer to get the desired number of channels and image size
        layers.append(nn.Upsample(scale_factor=2, mode='nearest'))
        layers.append(nn.Conv2d(current_ngf, nc, 3, 1, 1, bias=False))
        layers.append(nn.Tanh())

        self.main = nn.Sequential(*layers)
        
    def forward(self, input):
        return self.main(input)


class Discriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, loss='BCE'):
        super(Discriminator, self).__init__()

        num_layers = int(np.log2(image_size)) - 3
        layers = []

        layers.append(nn.Conv2d(nc, ndf, 4, 2, 1, bias=False))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        layers.append(nn.Dropout(0.25))

        current_ndf = ndf
        for _ in range(num_layers):
            layers.append(nn.Conv2d(current_ndf, current_ndf * 2, 4, 2, 1, bias=False))
            layers.append(nn.BatchNorm2d(current_ndf * 2))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            layers.append(nn.Dropout(0.25))
            current_ndf = current_ndf * 2

        layers.append(nn.Conv2d(current_ndf, 1, 4, 1, 0, bias=False))
        if loss == 'BCE':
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
    def __init__(self, dataset, dataloader, image_size, nz, ngf, ndf, nc, lr, beta1=0.5, beta2=0.999,
                 loss_function='BCE'):
        super(DCGAN, self).__init__()

        loss_functions ={'BCE': nn.BCELoss, 'MSE': nn.MSELoss, 'BCEWithLogits': nn.BCEWithLogitsLoss}
        
        self.params = {'image_size': image_size, 'nz': nz, 'ngf': ngf, 'ndf': ndf, 'nc': nc, 'lr': lr,
                       'beta1': beta1, 'beta2': beta2, 'loss_function': loss_function}

        self.device = torch.device("cuda:0" if (torch.cuda.is_available()) else "cpu")
        self.generator = Generator(image_size, nz, ngf, nc).to(self.device)
        self.discriminator = Discriminator(image_size, ndf, nc, loss_function).to(self.device)
        self.dataset = dataset
        self.dataloader = dataloader
        self.optimizerD = optim.Adam(self.discriminator.parameters(), lr=lr, betas=(beta1, beta2))
        self.optimizerG = optim.Adam(self.generator.parameters(), lr=lr, betas=(beta1, beta2))
        self.criterion = loss_functions[loss_function]()
        self.history = {'G_losses': [], 'D_losses': []}

        self.generator.apply(weights_init)
        self.discriminator.apply(weights_init)
        

    @classmethod
    def from_saved_model(model_path):
        dcgan = DCGAN(None, None, 0, 0, 0, 0, 0, 0)
        dcgan.load(model_path)
        return dcgan

    def train(self, num_epochs, flip_labels=False, label_noise=0):
        for epoch in range(num_epochs):
            for i, data in enumerate(self.dataloader, 0):
                real_cpu = data
                real_cpu = real_cpu.to(self.device)
                b_size = real_cpu.size(0)
                label = torch.full((b_size,), 1., dtype=torch.float, device=self.device)

                real_label = torch.full((b_size,), 1., dtype=torch.float, device=self.device)
                fake_label = torch.full((b_size,), 0., dtype=torch.float, device=self.device)

                if label_noise > 0:
                    real_label -= torch.rand_like(real_label) * label_noise
                    fake_label += torch.rand_like(fake_label) * label_noise

                if flip_labels:
                    real_label, fake_label = fake_label, real_label

                # Train Discriminator on real images
                self.discriminator.zero_grad()
                output = self.discriminator(real_cpu).view(-1)
                errD_real = self.criterion(output, real_label)
                errD_real.backward()
                D_x = output.mean().item()

                # Generate fake images
                noise = torch.randn(b_size, self.params['nz'], 1, 1, device=self.device)
                fake = self.generator(noise)

                # Train Discriminator on fake images
                output = self.discriminator(fake.detach()).view(-1)
                errD_fake = self.criterion(output, fake_label)
                errD_fake.backward()
                D_G_z1 = output.mean().item()
                errD = errD_real + errD_fake
                self.optimizerD.step()

                # Train Generator
                self.generator.zero_grad()
                output = self.discriminator(fake).view(-1)
                errG = self.criterion(output, real_label)
                errG.backward()
                D_G_z2 = output.mean().item()
                self.optimizerG.step()

                if i % 50 == 0:
                    print(f'[{epoch:3}/{num_epochs:3}][{i:4}/{len(self.dataloader):4}] | '
                        f'Loss_D: {errD.item():.4f} | Loss_G: {errG.item():.4f} | '
                        f'D(x): {D_x:.4f} D(G(z)): {D_G_z1:.4f}/{D_G_z2:.4f}')

                self.history['D_losses'].append(errD.item())
                self.history['G_losses'].append(errG.item())

            self.save_epochs(epoch)

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path, map_location=self.device))

    def generate(self, num_images):
        with torch.no_grad():
            noise = torch.randn(num_images, nz, 1, 1, device=self.device)
            gen = self.generator(noise).detach().cpu()
            return gen

    # Save some generated images each epoch to visualize the progress
    def save_epochs(self, epoch, path='samples_epochs', size=8):
        with torch.no_grad():
            noise = torch.randn(size * size, nz, 1, 1, device=self.device)
            gen = self.generator(noise).detach().cpu()
            os.makedirs(path, exist_ok=True)
            if self.dataset.extension == 'tif' or self.dataset.extension == 'tiff':
                if self.params['nc'] == 4:
                    plot = visualize_tif_4_channel(gen, size)
                elif self.params['nc'] == 7:
                    plot = visualize_tif_7_channel(gen, size)
                plot.savefig(f'{path}/samples_epoch_{epoch:03}.png')
            else:
                vutils.save_image(gen, f'{path}/samples_epoch_{epoch:03}.png', nrow=size, normalize=True)


    def init_with_exisitng_model(self, path):
        #initalize discriminator and generator with existing model
        pass


    def plot_history(self):
        plt.figure(figsize=(10,5))
        plt.title("Generator and Discriminator Loss During Training")
        plt.plot(self.history['G_losses'],label="G")
        plt.plot(self.history['D_losses'],label="D")
        plt.xlabel("iterations")
        plt.ylabel("Loss")
        plt.legend()
        plt.show()

