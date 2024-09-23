import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils import spectral_norm
import torchvision.utils as vutils
import numpy as np
import matplotlib.pyplot as plt
from Dataset import visualize_tif_4_channel, visualize_tif_7_channel
from Generators import AttnGenerator as Generator
from Discriminators import AttnDiscriminator as Discriminator
from utils import weights_init
from LossFunctions import GradientPenalty

class WSAGANGP(nn.Module):
    def __init__(self, dataset, dataloader, image_size, nz, ngf, ndf, nc, lr_G, lr_D, beta1=0, beta2=0.9):
        super(WSAGANGP, self).__init__()
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.nz = nz
        self.generator = Generator(image_size, nz, ngf, nc).to(self.device)
        self.discriminator = Discriminator(image_size, ndf, nc).to(self.device)
        self.dataset = dataset
        self.dataloader = dataloader
        self.optimizerG = optim.Adam(self.generator.parameters(), lr=lr_G, betas=(beta1, beta2))
        self.optimizerD = optim.Adam(self.discriminator.parameters(), lr=lr_D, betas=(beta1, beta2))
        self.history = {'G_losses': [], 'D_losses': []}

        self.params = {'image_size': image_size, 'nz': nz, 'ngf': ngf, 'ndf': ndf, 'nc': nc, 'lr_G': lr_G, 'lr_D': lr_D, 'beta1': beta1, 'beta2': beta2}
        self.generator.apply(weights_init)
        self.discriminator.apply(weights_init)

    def train(self, num_epochs, disc_iters=1, label_noise=0, flip_labels=False, checkpoint=None):
        for epoch in range(num_epochs):
            for i, data in enumerate(self.dataloader):
                real_images = data.to(self.device)
                b_size = real_images.size(0)
                noise = torch.randn(b_size, self.nz, 1, 1, device=self.device)

                # Train Discriminator
                for _ in range(disc_iters):
                    self.discriminator.zero_grad()
                    fake_images = self.generator(noise).detach()
                    output_real = self.discriminator(real_images)
                    output_fake = self.discriminator(fake_images)
                    gp = GradientPenalty(self.discriminator, real_images, fake_images, self.device)
                    errD = -torch.mean(output_real) + torch.mean(output_fake) + gp
                    errD.backward()
                    self.optimizerD.step()

                D_x = output_real.mean().item()
                D_G_z1 = output_fake.mean().item()

                # Train Generator
                self.generator.zero_grad()
                fake_images = self.generator(noise)
                output_fake = self.discriminator(fake_images)
                errG = -torch.mean(output_fake)
                errG.backward()
                self.optimizerG.step()

                D_G_z2 = output_fake.mean().item()

                if i % 50 == 0:
                    print(f'[{epoch}/{num_epochs}][{i}/{len(self.dataloader)}] '
                        f'Loss_D: {errD.item():.4f} | Loss_G: {errG.item():.4f} | '
                        f'D(x): {D_x:.4f} | D(G(z)): {D_G_z1:.4f}/{D_G_z2:.4f}')

                self.history['D_losses'].append(errD.item())
                self.history['G_losses'].append(errG.item())

            self.save_samples(epoch)

    def save_samples(self, epoch, path='samples_epochs', size=8):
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

    def save(self, path):
        torch.save({
            'generator': self.generator.state_dict(),
            'discriminator': self.discriminator.state_dict(),
            'optimizerG': self.optimizerG.state_dict(),
            'optimizerD': self.optimizerD.state_dict(),
            'history': self.history,
            'params': self.params

        }, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.generator.load_state_dict(checkpoint['generator'])
        self.discriminator.load_state_dict(checkpoint['discriminator'])
        self.optimizerG.load_state_dict(checkpoint['optimizerG'])
        self.optimizerD.load_state_dict(checkpoint['optimizerD'])
        self.history = checkpoint['history']
        self.params = checkpoint['params']
