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
#https://medium.com/@utk.is.here/keep-calm-and-train-a-gan-pitfalls-and-tips-on-training-generative-adversarial-networks-edd529764aa9
#https://neptune.ai/blog/gan-loss-functions
#https://pytorch.org/docs/stable/notes/amp_examples.html
#https://github.com/vdumoulin/conv_arithmetic/blob/master/README.md
#https://github.com/EmilienDupont/wgan-gp/blob/master/training.py
...
"""


import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
from Dataset import visualize_tif_4_channel, visualize_tif_7_channel
import numpy as np

#=============================== Loss Function Wrapper ==============================

class GeneratorLoss(nn.Module):
    '''
        Bacisc loss function for the generator.
    '''
    def __init__(self, loss_fn=nn.BCELoss()):
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, discriminator_output, labels):
        return self.loss_fn(discriminator_output, labels)

class DiscriminatorLoss(nn.Module):
    '''
        Basic loss function for the discriminator. Computes the loss for real and fake images.
    '''
    def __init__(self, loss_fn_real=nn.BCELoss(), loss_fn_fake=nn.BCELoss()):
        super().__init__()
        self.loss_fn_real = loss_fn_real
        self.loss_fn_fake = loss_fn_fake

    def forward(self, discriminator_output_real, discriminator_output_fake, real_label, fake_label):
        loss_real = self.loss_fn_real(discriminator_output_real, real_label)
        loss_fake = self.loss_fn_fake(discriminator_output_fake, fake_label)
        return loss_real + loss_fake

class ImageLevelLoss(nn.Module):
    '''
        Loss function based on the difference between generated and real images.
    '''
    def __init__(self, loss_fn=nn.L1Loss()):
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, generated_images, real_images):
        return self.loss_fn(generated_images, real_images)


class LossWrapper(nn.Module):
    '''
        Used to combine multiple loss functions with different weights.
    '''
    def __init__(self, loss_functions, weights):
        super().__init__()
        assert len(loss_functions) == len(weights), "Number of loss functions must match number of weights."
        self.loss_functions = loss_functions
        self.weights = weights

    def forward(self, inputs_dict):
        total_loss = 0
        for loss_fn, weight in zip(self.loss_functions, self.weights):
            if isinstance(loss_fn, GeneratorLoss):
                total_loss += weight * loss_fn(inputs_dict['discriminator_output_real'], inputs_dict['real_label'])
            elif isinstance(loss_fn, DiscriminatorLoss):
                total_loss += weight * loss_fn(inputs_dict['discriminator_output_real'], inputs_dict['discriminator_output_fake']
                                               ,inputs_dict['real_label'], inputs_dict['fake_label'])
            elif isinstance(loss_fn, ImageLevelLoss):
                total_loss += weight * loss_fn(inputs_dict['generated_images'], inputs_dict['real_images'])
            elif isinstance(loss_fn, WassersteinDisc):
                total_loss += weight * loss_fn(inputs_dict['discriminator_output_real'], inputs_dict['discriminator_output_fake'])
            elif isinstance(loss_fn, WassersteinGen):
                total_loss += weight * loss_fn(inputs_dict['discriminator_output_fake'])
            elif isinstance(loss_fn, GradientPenalty):
                total_loss = loss_fn(inputs_dict['real_images'], inputs_dict['generated_images'], inputs_dict['discriminator'])

        return total_loss

#=============================== Custom Loss Functions ==============================


class MaskLoss(nn.Module):
    '''
        Type of image loss that only considers the mask of the image.
    '''
    def __init__(self, loss_fn=nn.L1Loss(), mask_index=3):
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, generated_images, real_images):
        generated_masks = generated_images[:, mask_index, :, :]
        real_masks = real_images[:, mask_index, :, :]

        return self.loss_fn(generated_masks, real_masks)


class GradientPenalty(nn.Module):
    '''
        Gradient penalty loss function for the WGAN.
    '''
    def __init__(self, lambda_gp=10):
        super().__init__()
        self.lambda_gp = lambda_gp

    def forward(self, real_data, fake_data, discriminator):
        batch_size = real_data.size(0)
        alpha = torch.rand(batch_size, 1, 1, 1, device=real_data.device)
        alpha = alpha.expand_as(real_data)
        interpolated = alpha * real_data + (1 - alpha) * fake_data
        interpolated = interpolated.requires_grad_(True)

        prob_interpolated = discriminator(interpolated)
        gradients = torch.autograd.grad(outputs=prob_interpolated, inputs=interpolated,
                                        grad_outputs=torch.ones_like(prob_interpolated).to(real_data.device),
                                        create_graph=True, retain_graph=True, only_inputs=True)[0]
        gradients = gradients.view(batch_size, -1)
        gradient_norm = gradients.norm(2, dim=1)
        gradient_penalty = self.lambda_gp * ((gradient_norm - 1) ** 2).mean()
        
        return gradient_penalty



# Seperate loss functions for Disc and Gen due to current implementation of inputs to LossWrapper
class WassersteinDisc(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, disc_output_real, disc_output_fake):
        return disc_output_fake.mean() - disc_output_real.mean()
    
class WassersteinGen(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, disc_output_fake):
        return -disc_output_fake.mean()
    

#=============================== Models ==============================


class Generator(nn.Module):
    def __init__(self, image_size, nz, ngf, nc):
        super(Generator, self).__init__()

        #Inverse of 2**num_layers = image_size
        num_layers = int(np.log2(image_size)) - 3
        layers = []

        #use batch normalization and a leaky ReLU activation
        layers.append(nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False))
        layers.append(nn.BatchNorm2d(ngf * 8)) # try to remove
        layers.append(nn.LeakyReLU(0.2, inplace=False))
        # layers.append(nn.AveragePool2d(2, 2))

        #Half the depth and double the width and height of the previous layer.
        current_ngf = ngf * 8
        for _ in range(num_layers):
            layers.append(nn.Upsample(scale_factor=2, mode='nearest'))
            layers.append(nn.Conv2d(current_ngf, current_ngf // 2, 3, 1, 1, bias=False))
            layers.append(nn.BatchNorm2d(current_ngf // 2))
            layers.append(nn.LeakyReLU(0.2, inplace=False))
            current_ngf = current_ngf // 2

        # Final layer to get the desired number of channels and image size
        layers.append(nn.Upsample(scale_factor=2, mode='nearest'))
        layers.append(nn.Conv2d(current_ngf, nc, 3, 1, 1, bias=False))
        layers.append(nn.Tanh())

        self.main = nn.Sequential(*layers)

    def forward(self, input):
        return self.main(input)


class Discriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True):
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
        if use_sigmoid:
            layers.append(nn.Sigmoid())

        self.main = nn.Sequential(*layers)

    def forward(self, input):
        return self.main(input)


def weights_init(m):
    if isinstance(m, nn.Conv2d):
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

class DCGAN(nn.Module):
    def __init__(self, dataset, dataloader, image_size, nz, ngf, ndf, nc, lr,
                 G_loss_fn, D_loss_fn, beta1=0.5, beta2=0.999):
        super().__init__()
        self.params = {'image_size': image_size, 'nz': nz, 'ngf': ngf, 'ndf': ndf, 'nc': nc}
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.generator = Generator(image_size, nz, ngf, nc).to(self.device)
        # Make sure to set use_sigmoid according to the loss function you are using. True for BCELoss
        self.discriminator = Discriminator(image_size, ndf, nc, use_sigmoid=False).to(self.device)
        self.dataset = dataset
        self.dataloader = dataloader
        self.optimizerD = optim.Adam(self.discriminator.parameters(), lr=lr, betas=(beta1, beta2))
        self.optimizerG = optim.Adam(self.generator.parameters(), lr=lr, betas=(beta1, beta2))
        self.G_loss_fn = G_loss_fn
        self.D_loss_fn = D_loss_fn
        self.history = {'G_losses': [], 'D_losses': []}
        self.generator.apply(weights_init)
        self.discriminator.apply(weights_init)

    def update_inputs(self, real_images, fake_images, real_label, fake_label):
        '''
        What I came up with to generalize the types of losses that can be used.
        Not ideal but it works. Consumes more memory.
        Sometime creates issues because of the need to recompute the tensors.
        '''

        self.inputs_dict = {
            'discriminator_output_real': self.discriminator(real_images),
            'discriminator_output_fake': self.discriminator(fake_images),
            'real_label': real_label,
            'fake_label': fake_label,
            'generated_images': fake_images,
            'real_images': real_images,
            'discriminator': self.discriminator,
        }


    def train(self, num_epochs, flip_labels=False, label_noise=0):
        for epoch in range(num_epochs):
            for i, data in enumerate(self.dataloader):
                real_images = data.to(self.device)
                batch_size = real_images.size(0)

                real_label = torch.full((batch_size, 1, 1, 1), 1.0, device=self.device)
                fake_label = torch.full((batch_size, 1, 1, 1), 0.0, device=self.device)

                if label_noise > 0:
                    real_label -= torch.rand_like(real_label) * label_noise
                    fake_label += torch.rand_like(fake_label) * label_noise

                if flip_labels:
                    real_label, fake_label = fake_label, real_label

                noise = torch.randn(batch_size, self.params['nz'], 1, 1, device=self.device)
                fake_images = self.generator(noise)

                # Update Discriminator
                self.discriminator.zero_grad()
                real_output = self.discriminator(real_images)
                fake_output = self.discriminator(fake_images.detach())

                self.update_inputs(real_images, fake_images, real_label, fake_label)
                
                D_loss = self.D_loss_fn(self.inputs_dict)
                D_loss.backward()
                self.optimizerD.step()

                # Update Generator
                self.generator.zero_grad()
                fake_images = self.generator(noise)
                fake_output = self.discriminator(fake_images)

                self.update_inputs(real_images, fake_images, real_label, fake_label)

                G_loss = self.G_loss_fn(self.inputs_dict)
                G_loss.backward()
                self.optimizerG.step()

                # Compute metrics
                D_x = real_output.mean().item() 
                D_G_z1 = fake_output.mean().item()
                D_G_z2 = self.discriminator(self.generator(noise)).mean().item()

                if i % 50 == 0:
                    print(f'[{epoch:3}/{num_epochs:3}][{i:4}/{len(self.dataloader):4}] | '
                        f'Loss_D: {D_loss.item():.4f} | Loss_G: {G_loss.item():.4f} | '
                        f'D(x): {D_x:.4f} D(G(z)): {D_G_z1:.4f}/{D_G_z2:.4f}')

                self.history['D_losses'].append(D_loss.item())
                self.history['G_losses'].append(G_loss.item())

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


    def plot_disc_probs(self, num_batches=10):
        real_images = []
        generated_images = []
        with torch.no_grad():
            for i, data in enumerate(self.dataloader):
                if i >= num_batches:
                    break
                real_images.append(torch.sigmoid(self.discriminator(data.to(self.device))).mean().item())
                noise = torch.randn(data.size(0), self.params['nz'], 1, 1, device=self.device)
                generated_images.append(torch.sigmoid(self.discriminator(self.generator(noise))).mean().item())
            
        plt.figure(figsize=(8, 6))
        plt.scatter(range(len(real_images)), real_images, color='blue', label='Real Images')
        plt.scatter(range(len(generated_images)), generated_images, color='red', label='Generated Images')
        plt.axhline(0.5, color='grey', linestyle='--', linewidth=1)
        plt.xlabel('Batch Index')
        plt.ylabel('Discriminator Probability')
        plt.title('Discriminator Probability Plot')
        plt.legend()
        plt.show()


    def plot_history(self):
        plt.figure(figsize=(10,5))
        plt.title("Generator and Discriminator Loss During Training")
        plt.plot(self.history['G_losses'],label="G")
        plt.plot(self.history['D_losses'],label="D")
        plt.xlabel("iterations")
        plt.ylabel("Loss")
        plt.legend()
        plt.show()
