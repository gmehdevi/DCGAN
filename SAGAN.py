"""
Useful Resources:
=================
- https://github.com/heykeetae/Self-Attention-GAN
- https://arxiv.org/abs/1805.08318
- https://github.com/pytorch/pytorch/issues/18182
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
import numpy as np
import matplotlib.pyplot as plt
from torch.nn.utils import spectral_norm
from Dataset import visualize_tif_4_channel, visualize_tif_7_channel
from Generators import AttnGenerator as Generator
from Discriminators import AttnDiscriminator as Discriminator
from utils import weights_init

class SAGAN(nn.Module):
    def __init__(self, dataset, dataloader, image_size, nz, ngf, ndf, nc, lr_G, lr_D, beta1=0.5, beta2=0.999,
                 loss_function='BCE'):
        super(SAGAN, self).__init__()

        loss_functions = {'BCE': nn.BCELoss, 'MSE': nn.MSELoss, 'BCEWithLogits': nn.BCEWithLogitsLoss}

        self.params = {
            'image_size': image_size,
            'nz': nz,
            'ngf': ngf,
            'ndf': ndf,
            'nc': nc,
            'lr': lr,
            'beta1': beta1,
            'beta2': beta2,
            'loss_function': loss_function
        }

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.generator = Generator(image_size, nz, ngf, nc).to(self.device)
        self.discriminator = Discriminator(image_size, ndf, nc, loss_function).to(self.device)
        self.dataset = dataset
        self.dataloader = dataloader
        self.optimizerD = optim.Adam(self.discriminator.parameters(), lr=lr_G, betas=(beta1, beta2))
        self.optimizerG = optim.Adam(self.generator.parameters(), lr=lr_D, betas=(beta1, beta2))
        self.criterion = loss_functions[loss_function]()
        self.history = {'G_losses': [], 'D_losses': []}

        self.generator.apply(weights_init)
        self.discriminator.apply(weights_init)


    def train(self, num_epochs, flip_labels=False, label_noise=0, disc_iters=1):
        for epoch in range(num_epochs):
            for i, data in enumerate(self.dataloader, 0):
                real_images = data.to(self.device)
                b_size = real_images.size(0)

                real_label = torch.full((b_size,), 1., dtype=torch.float, device=self.device)
                fake_label = torch.full((b_size,), 0., dtype=torch.float, device=self.device)

                if label_noise > 0:
                    real_label -= torch.rand_like(real_label) * label_noise
                    fake_label += torch.rand_like(fake_label) * label_noise

                if flip_labels:
                    real_label, fake_label = fake_label, real_label

                # Training Discriminator
                for _ in range(disc_iters):
                    self.discriminator.zero_grad()

                    # Real images
                    output_real = self.discriminator(real_images).view(-1)
                    errD_real = self.criterion(output_real, real_label)
                    D_x = output_real.mean().item()

                    # Generate fake images
                    noise = torch.randn(b_size, self.params['nz'], 1, 1, device=self.device)
                    fake_images = self.generator(noise)

                    # Fake images
                    output_fake = self.discriminator(fake_images.detach()).view(-1)
                    errD_fake = self.criterion(output_fake, fake_label)
                    D_G_z1 = output_fake.mean().item()

                    # Backprop and optimize
                    errD = errD_real + errD_fake
                    errD.backward()
                    self.optimizerD.step()

                # Training Generator
                self.generator.zero_grad()
                output = self.discriminator(fake_images).view(-1)
                errG = self.criterion(output, real_label)
                errG.backward()
                D_G_z2 = output.mean().item()
                self.optimizerG.step()

                if i % 50 == 0:
                    print(f'[{epoch:3}/{num_epochs:3}][{i:4}/{len(self.dataloader):4}] | '
                          f'Loss_D: {errD.item():.4f} | Loss_G: {errG.item():.4f} | '
                          f'D(x): {D_x:.4f} | D(G(z)): {D_G_z1:.4f}/{D_G_z2:.4f}')

                self.history['D_losses'].append(errD.item())
                self.history['G_losses'].append(errG.item())

            self.save_epochs(epoch)

    def save(self, path):
        torch.save({
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'optimizerG_state_dict': self.optimizerG.state_dict(),
            'optimizerD_state_dict': self.optimizerD.state_dict(),
            'params': self.params,
            'history': self.history
        }, path)
        print(f"Model saved to {path}")

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.optimizerG.load_state_dict(checkpoint['optimizerG_state_dict'])
        self.optimizerD.load_state_dict(checkpoint['optimizerD_state_dict'])
        self.params = checkpoint['params']
        self.history = checkpoint['history']
        print(f"Model loaded from {path}")

    def generate(self, num_images):
        with torch.no_grad():
            noise = torch.randn(num_images, self.params['nz'], 1, 1, device=self.device)
            gen_images = self.generator(noise).detach().cpu()
            return gen_images

    def save_epochs(self, epoch, path='samples_epochs', size=8):
        with torch.no_grad():
            noise = torch.randn(size * size, self.params['nz'], 1, 1, device=self.device)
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


