import torch
import torch.nn as nn

#https://iopscience.iop.org/article/10.1088/2632-2153/ad1f77

'''
It came to my attention various types of GANs differ mainly in the loss functions used to train the generator and discriminator.
The following code snippet is a collection of custom loss functions that can be used to train the multiGAN model.
'''

#=============================== Loss Function Wrapper ==============================

class ImageBasedLoss(nn.Module):
    '''
        Loss function based on the difference between generated and real images.
    '''
    def __init__(self, loss_fn=nn.L1Loss()):
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, generated_images, real_images):
        return self.loss_fn(generated_images, real_images)

class LabelBasedLoss(nn.Module):
    '''
        Loss function based on the labels of the real and fake images.
    '''
    def __init__(self, loss_fn=nn.MSELoss()):
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, disc_output_real, disc_output_fake, real_label, fake_label):
        return self.loss_fn(disc_output_real, disc_output_fake, real_label, fake_label)

class OutputBasedLoss(nn.Module):
    '''
        Loss function based on the output of the discriminator.
    '''
    def __init__(self, loss_fn=nn.MSELoss()):
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, disc_output_real, disc_output_fake):
        return self.loss_fn(disc_output_real, disc_output_fake)

class GradientPenalty(nn.Module):
    '''
        Gradient penalty loss function.
    '''
    def __init__():
        super().__init__()

    def forward(discriminator, real_samples, fake_samples, device='cuda', lambda_gp=10):
        batch_size = real_samples.size(0)
        epsilon = torch.rand(batch_size, 1, 1, 1, device=device, requires_grad=True)

        interpolated = epsilon * real_samples + (1 - epsilon) * fake_samples
        interpolated.requires_grad_(True)

        interpolated_validity = discriminator(interpolated)

        gradients = torch.autograd.grad(
            outputs=interpolated_validity,
            inputs=interpolated,
            grad_outputs=torch.ones_like(interpolated_validity, device=device),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]

        gradients = gradients.view(batch_size, -1)
        gradient_norm = gradients.norm(2, dim=1)
        gradient_penalty = lambda_gp * ((gradient_norm - 1) ** 2).mean()

        return gradient_penalty


class LossWrapper(nn.Module):
    """
    Wrapper to combine multiple loss functions with different weights.
    """
    def __init__(self, loss_functions, weights):
        super().__init__()
        assert len(loss_functions) == len(weights), "Number of loss functions must match number of weights."
        self.loss_functions = loss_functions
        self.weights = weights

    def forward(self, inputs_dict):
        total_loss = 0
        for loss_fn, weight in zip(self.loss_functions, self.weights):
            if isinstance(loss_fn, LabelBasedLoss):
                total_loss += weight * loss_fn(inputs_dict['disc_out_real'], inputs_dict['disc_out_fake'],
                                               inputs_dict['real_label'], inputs_dict['fake_label'])
            elif isinstance(loss_fn, ImageBasedLoss):
                total_loss += weight * loss_fn(inputs_dict['fake_images'], inputs_dict['real_images'])
            elif isinstance(loss_fn, OutputBasedLoss):
                total_loss += weight * loss_fn(inputs_dict['disc_out_real'], inputs_dict['disc_out_fake'])
            elif isinstance(loss_fn, GradientPenalty):
                total_loss += weight * loss_fn(inputs_dict['discriminator'], inputs_dict['real_images'], inputs_dict['fake_images'])
            elif isinstance(loss_fn, WassersteinGen):
                total_loss += weight * loss_fn(inputs_dict['disc_out_fake'])
            elif isinstance(loss_fn, GeneratorLoss):
                total_loss += weight * loss_fn(inputs_dict['disc_out_fake'], inputs_dict['real_label'])
        return total_loss

#=============================== Custom Loss Functions ==============================

class GeneratorLoss(nn.Module):
    '''
        Bacisc loss function for the generator.
    '''
    def __init__(self, loss_fn=nn.BCELoss()):
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, discriminator_output, labels):
        return self.loss_fn(discriminator_output, labels)


# Could potentially adapt to use different loss functions for real and fake images
class DiscriminatorLoss(LabelBasedLoss):
    '''
        Basic loss function for the discriminator. Computes the loss for real and fake images.
    '''
    def forward(self, disc_out_real, disc_out_fake, real_label, fake_label):
        loss_real = self.loss_fn(disc_out_real, real_label)
        loss_fake = self.loss_fn(disc_out_fake, fake_label)
        return loss_real + loss_fake


class MaskLoss(ImageBasedLoss):
    '''
        Type of image loss that only considers the mask of the image.
    '''
    def forward(self, generated_images, real_images):
        generated_masks = generated_images[:, mask_index, :, :]
        real_masks = real_images[:, mask_index, :, :]

        return self.loss_fn(generated_masks, real_masks)

# WGAN-GP
class WassersteinDisc(OutputBasedLoss):
    def forward(self, disc_output_real, disc_output_fake):
        return disc_output_fake.mean() - disc_output_real.mean()


class WassersteinGen(nn.Module):
    def forward(self, disc_output_fake):
        return -disc_output_fake.mean()

# RALSGAN
class RelLSDisc(OutputBasedLoss):
    def forward(self, disc_output_real, disc_output_fake):
        return (torch.mean((disc_output_real - torch.mean(disc_output_fake) - 1)**2) +
                torch.mean((disc_output_fake - torch.mean(disc_output_real) + 1)**2)) / 2

class RelLSGen(OutputBasedLoss):

    def forward(self, disc_output_real, disc_output_fake):
        return (torch.mean((disc_output_fake - torch.mean(disc_output_real) - 1)**2) +
                torch.mean((disc_output_real - torch.mean(disc_output_fake) + 1)**2)) / 2

# RAGAN
class RelDisc(LabelBasedLoss):
    def forward(self, disc_output_real, disc_output_fake, real_label, fake_label):
        return (torch.mean((disc_output_real - torch.mean(disc_output_fake) - real_label)**2) +
                torch.mean((disc_output_fake - torch.mean(disc_output_real) + fake_label)**2)) / 2

class RelGen(LabelBasedLoss):

    def forward(self, disc_output_real, disc_output_fake, real_label, fake_label):
        return (torch.mean((disc_output_fake - torch.mean(disc_output_real) - fake_label)**2) +
                torch.mean((disc_output_real - torch.mean(disc_output_fake) + real_label)**2)) / 2
