#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Based on DCGAN Tutorial by `Nathan Inkawhich <https://github.com/inkawhich>`
==============

Useful Resources:
==================
https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html
https://github.com/soumith/ganhacks/tree/master
https://medium.com/@utk.is.here/keep-calm-and-train-a-gan-pitfalls-and-tips-on-training-generative-adversarial-networks-edd529764aa9
https://distill.pub/2016/deconv-checkerboard/
https://github.com/vdumoulin/conv_arithmetic/blob/master/README.md
https://neptune.ai/blog/gan-loss-functions
https://pytorch.org/docs/stable/notes/amp_examples.html
https://github.com/EmilienDupont/wgan-gp/blob/master/training.py
https://github.com/kobeshegu/awesome-few-shot-generation
...

Concerning spectral normalization, note that for constraining the Lipschitz constant of the models,
nn.utils.spectral_norm can be applied on the entire model, although it is more common to apply it layer-wise.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils import spectral_norm
import torchvision.utils as vutils
from Dataset import visualize_tif_4_channel, visualize_tif_7_channel
import numpy as np
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import ReduceLROnPlateau, CyclicLR
from utils import weights_init

# Import metrics and auto-detection functions from utils (or Metrics.py)
from utils import metrics_dict, auto_detect_metric_key, wasserstein_distance_metric

class MultiGAN(nn.Module):
    def __init__(self, Generator, Discriminator, dataset, dataloader, image_size, nz, ngf, ndf, nc, lr_G, lr_D,
                 G_loss_fn, D_loss_fn, beta1=0.5, beta2=0.999):
        super().__init__()
        self.params = {'image_size': image_size, 'nz': nz, 'ngf': ngf, 'ndf': ndf, 'nc': nc,
                       'lr_G': lr_G, 'lr_D': lr_D}
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        # For WGAN-GP, use_sigmoid should be False.
        self.generator = Generator(image_size, nz, ngf, nc, use_tanh=True).to(self.device)
        self.discriminator = Discriminator(image_size, ndf, nc, use_sigmoid=True).to(self.device)

        self.dataset = dataset
        self.dataloader = dataloader

        self.generator.apply(weights_init)
        self.discriminator.apply(weights_init)
        # Note: discriminator uses lr_D, generator uses lr_G.
        self.optimizerD = optim.Adam(self.discriminator.parameters(), lr=lr_D, betas=(beta1, beta2))
        self.optimizerG = optim.Adam(self.generator.parameters(), lr=lr_G, betas=(beta1, beta2))

        self.G_loss_fn = G_loss_fn
        self.D_loss_fn = D_loss_fn
        
        self.history = {'G_losses': [], 'D_losses': []}

    def update_inputs(self, real_images, fake_images, real_label, fake_label):
        self.inputs_dict = {
            'disc_real': self.discriminator(real_images),
            'disc_fake': self.discriminator(fake_images),
            'real_label': real_label,
            'fake_label': fake_label,
            'real_images': real_images,
            'fake_images': fake_images,
            'discriminator': self.discriminator,
            'cached_metrics': {}
        }


    def compute_metrics_str(self):
        """
        Computes and returns a string representation of the metrics that are relevant
        to the current loss functions. It always includes discriminator means. Additionally,
        if the auto-detect function finds that the discriminator loss uses a Wasserstein loss,
        then the Wasserstein distance ("Wd") is included. If it uses a GradientPenalty, then
        the gradient penalty ("gp") is included. In either case, the average gradient norm ("grad_norm")
        is also printed.
        """
        relevant = ['disc_means']  # always show basic discriminator means
        detected = auto_detect_metric_key(self.D_loss_fn)
        if detected == "Wd":
            relevant.append("Wd")
        elif detected == "gradient_penalty":
            relevant.append("gp")
        if detected is not None:
            relevant.append("grad_norm")
        
        metric_strs = []
        for k in relevant:
            if k in metrics_dict:
                value = metrics_dict[k](self.inputs_dict)
                if isinstance(value, dict):
                    for sub_key, sub_value in value.items():
                        metric_strs.append(f"{sub_key}: {sub_value:.4f}")
                else:
                    metric_strs.append(f"{k}: {value:.4f}")
        return " | ".join(metric_strs)

    def detect_metric_key(self):
        """
        Auto-detect a relevant metric key based on the discriminator loss functions.
        """
        if hasattr(self.D_loss_fn, "loss_functions"):
            for lf in self.D_loss_fn.loss_functions:
                if lf.__class__.__name__.startswith("Wasserstein"):
                    return "Wd"
                elif isinstance(lf, torch.nn.Module) and lf.__class__.__name__.startswith("GradientPenalty"):
                    return "gradient_penalty"
        else:
            if self.D_loss_fn.__class__.__name__.startswith("Wasserstein"):
                return "Wd"
            elif isinstance(self.D_loss_fn, torch.nn.Module) and self.D_loss_fn.__class__.__name__.startswith("GradientPenalty"):
                return "gradient_penalty"
        return None

    def train(self, num_epochs, disc_iters=1, label_noise=0, flip_labels=False, checkpoint=None,
              compute_metrics=True, scheduler_type='plateau'):
        if scheduler_type == 'plateau':
            self.schedulerD = ReduceLROnPlateau(self.optimizerD, mode='min', factor=0.5, patience=10)
            self.schedulerG = ReduceLROnPlateau(self.optimizerG, mode='min', factor=0.5, patience=10)
        elif scheduler_type == 'cyclic':
            self.schedulerD = CyclicLR(self.optimizerD, base_lr=self.params['lr_D'],
                                       max_lr=self.params['lr_D'] * 10, step_size_up=1000)
            self.schedulerG = CyclicLR(self.optimizerG, base_lr=self.params['lr_G'],
                                       max_lr=self.params['lr_G'] * 10, step_size_up=1000)
        else:
            self.schedulerD = None
            self.schedulerG = None

        for epoch in range(num_epochs):
            for i, data in enumerate(self.dataloader):
                real_images = data.to(self.device)
                batch_size = real_images.size(0)
                real_label = torch.full((batch_size, 1, 1, 1), 1.0, device=self.device).view(-1)
                fake_label = torch.full((batch_size, 1, 1, 1), 0.0, device=self.device).view(-1)
                if label_noise > 0:
                    real_label -= torch.rand_like(real_label) * label_noise
                    fake_label += torch.rand_like(fake_label) * label_noise
                if flip_labels:
                    real_label, fake_label = fake_label, real_label
                noise = torch.randn(batch_size, self.params['nz'], 1, 1, device=self.device)

                # Update Discriminator
                for _ in range(disc_iters):
                    fake_images = self.generator(noise)
                    self.discriminator.zero_grad()
                    self.update_inputs(real_images, fake_images, real_label, fake_label)
                    D_loss = self.D_loss_fn(self.inputs_dict)
                    D_loss.backward()
                    self.optimizerD.step()
                D_G_z1 = self.inputs_dict['disc_fake'].mean().item()

                # Update Generator
                self.generator.zero_grad()
                fake_images = self.generator(noise)
                self.update_inputs(real_images, fake_images, real_label, fake_label)
                G_loss = self.G_loss_fn(self.inputs_dict)
                G_loss.backward()
                self.optimizerG.step()

                if not (i % 50):
                    if compute_metrics:
                        with torch.no_grad():
                            D_x = self.inputs_dict['disc_real'].mean().item()
                            D_G_z2 = self.inputs_dict['disc_fake'].mean().item()
                        metrics_str = self.compute_metrics_str()
                        print(f'[{epoch:3}/{num_epochs:3}][{i:4}/{len(self.dataloader):4}] | '
                              f'Loss_D: {D_loss.item():.4f} | Loss_G: {G_loss.item():.4f} | '
                              f'D(x): {D_x:.4f} | D(G(z)): {D_G_z1:.4f}/{D_G_z2:.4f} | {metrics_str}')
                    else:
                        print(f'[{epoch:3}/{num_epochs:3}][{i:4}/{len(self.dataloader):4}] | '
                              f'Loss_D: {D_loss.item():.4f} | Loss_G: {G_loss.item():.4f}')
                self.history['D_losses'].append(D_loss.item())
                self.history['G_losses'].append(G_loss.item())

            if self.schedulerD is not None:
                self.schedulerD.step(D_loss.item())
            if self.schedulerG is not None:
                self.schedulerG.step(G_loss.item())


            self.save_epochs(epoch)
            if checkpoint and epoch % checkpoint == 0:
                self.save(f'checkpoint_{epoch}')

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
        checkpoint = torch.load(path, weights_only=False)
        self.generator.load_state_dict(checkpoint['generator'])
        self.discriminator.load_state_dict(checkpoint['discriminator'])
        self.optimizerG.load_state_dict(checkpoint['optimizerG'])
        self.optimizerD.load_state_dict(checkpoint['optimizerD'])
        self.history = checkpoint['history']
        self.params = checkpoint['params']

    @classmethod
    def from_model_path(cls, path):
        checkpoint = torch.load(path, weights_only=False)
        params = checkpoint['params']
        image_size = params['image_size']
        nz = params['nz']
        ngf = params['ngf']
        ndf = params['ndf']
        nc = params['nc']
        lr_G = params['lr_G']
        lr_D = params['lr_D']
        G_loss_fn = checkpoint.get('G_loss_fn')
        D_loss_fn = checkpoint.get('D_loss_fn')
        dataset = checkpoint.get('dataset')
        dataloader = checkpoint.get('dataloader')
        model = cls(dataset=dataset, dataloader=dataloader,
                    image_size=image_size, nz=nz, ngf=ngf, ndf=ndf, nc=nc,
                    lr_G=lr_G, lr_D=lr_D,
                    G_loss_fn=G_loss_fn, D_loss_fn=D_loss_fn)
        model.load(path)
        return model

    def generate(self, num_images):
        with torch.no_grad():
            noise = torch.randn(num_images, self.params['nz'], 1, 1, device=self.device)
            gen = self.generator(noise).detach().cpu()
            return gen

    def save_epochs(self, epoch, path='samples_epochs', size=8):
        with torch.no_grad():
            noise = torch.randn(size * size, self.params['nz'], 1, 1, device=self.device)
            gen = self.generator(noise).detach().cpu()
            os.makedirs(path, exist_ok=True)
            if self.dataset.extension in ['tif', 'tiff']:
                if self.params['nc'] == 4:
                    plot = visualize_tif_4_channel(gen, size)
                elif self.params['nc'] == 7:
                    plot = visualize_tif_7_channel(gen, size)
                plot.savefig(f'{path}/samples_epoch_{epoch:03}.png')
            else:
                vutils.save_image(gen, f'{path}/samples_epoch_{epoch:03}.png', nrow=size, normalize=True)
