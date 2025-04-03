import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Available Loss functions:
    - ImageBasedLoss         : L1 difference between fake and real images.
    - LabelBasedLoss         : MSE loss based on discriminator outputs vs. target labels.
    - OutputBasedLoss        : Loss based on matching discriminator outputs.
    - GradientPenalty        : Interpolated gradient penalty (can be used as GP).
    - GeneratorLoss          : Basic generator loss (BCE, with Logits)
    - DiscriminatorLoss      : Basic discriminator loss (BCE, with Logits).
    - MaskLoss               : Penalizes deviations of a generated mask.
    - WassersteinDisc        : Wasserstein loss for the discriminator.
    - WassersteinGen         : Wasserstein loss for the generator.
    - RelLSDisc              : Least-squares relativistic loss for the discriminator.
    - RelLSGen               : Least-squares relativistic loss for the generator.
    - RelDisc                : Relativistic loss for the discriminator.
    - RelGen                 : Relativistic loss for the generator.
    - NonSaturatingGeneratorLoss : Non-saturating logistic loss for the generator.
    - NonSaturatingDiscriminatorLoss : Non-saturating logistic loss for the discriminator.
    - R1Regularization       : R1 gradient penalty computed on real images.
    - ModeSeekingLoss        : Encourages diversity in generated images.
    
    exptected keys for inputs dictionary:
        'disc_real'
        'disc_fake'
        'real_label'
        'fake_label'
        'real_images'
        'fake_images'
        'discriminator'
        'cached_metrics'

"""

#=============================== Basic Loss Functions ==============================

class ImageBasedLoss(nn.Module):
    """
    Loss based on the difference between fake and real images.
    """
    def __init__(self, loss_fn=nn.L1Loss()):
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, inputs):
        return self.loss_fn(inputs["fake_images"], inputs["real_images"])

class LabelBasedLoss(nn.Module):
    """
    Loss based on discriminator outputs versus target labels.
    """
    def __init__(self, loss_fn=nn.MSELoss()):
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, inputs):
        loss_real = self.loss_fn(inputs["disc_real"], inputs["real_label"])
        loss_fake = self.loss_fn(inputs["disc_fake"], inputs["fake_label"])
        return loss_real + loss_fake

class OutputBasedLoss(nn.Module):
    """
    Loss based on matching the outputs of the discriminator.
    """
    def __init__(self, loss_fn=nn.MSELoss()):
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, inputs):
        return self.loss_fn(inputs["disc_real"], inputs["disc_fake"])

class GradientPenalty(nn.Module):
    """
    Interpolated gradient penalty loss.
    """
    def __init__(self, lambda_gp=10, device='cuda'):
        super().__init__()
        self.lambda_gp = lambda_gp
        self.device = device

    def forward(self, inputs):
        discriminator = inputs["discriminator"]
        real_samples = inputs["real_images"]
        batch_size = real_samples.size(0)
        epsilon = torch.rand(batch_size, 1, 1, 1, device=self.device, requires_grad=True)
        # Use fake_images if provided, else fallback to real_samples.
        fake_samples = inputs.get("fake_images", real_samples)
        interpolated = epsilon * real_samples + (1 - epsilon) * fake_samples
        interpolated.requires_grad_(True)
        validity = discriminator(interpolated)
        grad_outputs = torch.ones_like(validity, device=self.device)
        gradients = torch.autograd.grad(
            outputs=validity,
            inputs=interpolated,
            grad_outputs=grad_outputs,
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        gradients = gradients.view(batch_size, -1)
        gradient_norm = gradients.norm(2, dim=1)
        return self.lambda_gp * ((gradient_norm - 1) ** 2).mean()


class GeneratorLoss(nn.Module):
    """
    Basic generator loss (e.g. using BCE).
    """
    def __init__(self, loss_fn=nn.BCELoss()):
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, inputs):
        return self.loss_fn(inputs["disc_fake"], inputs["real_label"])

class DiscriminatorLoss(nn.Module):
    """
    Basic discriminator loss (e.g. using BCE).
    """
    def __init__(self, loss_fn=nn.BCELoss()):
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, inputs):
        loss_real = self.loss_fn(inputs["disc_real"], inputs["real_label"])
        loss_fake = self.loss_fn(inputs["disc_fake"], inputs["fake_label"])
        return loss_real + loss_fake

class MaskLoss(nn.Module):
    """
    Loss that penalizes deviations in a generated mask.
    """
    def __init__(self, loss_fn=nn.L1Loss(), mask_index=0):
        super().__init__()
        self.loss_fn = loss_fn
        self.mask_index = mask_index
    
    def forward(self, inputs):
        mask = inputs["fake_images"][:, self.mask_index]
        return self.loss_fn(mask, torch.round(mask))

# Wasserstein losses
class WassersteinDisc(nn.Module):
    def forward(self, inputs):
        return inputs["disc_fake"].mean() - inputs["disc_real"].mean()

class WassersteinGen(nn.Module):
    def forward(self, inputs):
        return -inputs["disc_fake"].mean()

# Relativistic Least-Squares losses
class RelLSDisc(nn.Module):
    def forward(self, inputs):
        return (torch.mean((inputs["disc_real"] - torch.mean(inputs["disc_fake"]) - 1)**2) +
                torch.mean((inputs["disc_fake"] - torch.mean(inputs["disc_real"]) + 1)**2)) / 2

class RelLSGen(nn.Module):
    def forward(self, inputs):
        return (torch.mean((inputs["disc_fake"] - torch.mean(inputs["disc_real"]) - 1)**2) +
                torch.mean((inputs["disc_real"] - torch.mean(inputs["disc_fake"]) + 1)**2)) / 2

# Relativistic losses (using MSE)
class RelDisc(nn.Module):
    def __init__(self, loss_fn=nn.MSELoss()):
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, inputs):
        return (torch.mean((inputs["disc_real"] - torch.mean(inputs["disc_fake"]) - inputs["real_label"])**2) +
                torch.mean((inputs["disc_fake"] - torch.mean(inputs["disc_real"]) + inputs["fake_label"])**2)) / 2

class RelGen(nn.Module):
    def __init__(self, loss_fn=nn.MSELoss()):
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, inputs):
        return (torch.mean((inputs["disc_fake"] - torch.mean(inputs["disc_real"]) - inputs["fake_label"])**2) +
                torch.mean((inputs["disc_real"] - torch.mean(inputs["disc_fake"]) + inputs["real_label"])**2)) / 2

# Mode Seeking Loss to encourage diversity
class ModeSeekingLoss(nn.Module):
    def __init__(self, lambda_ms=1.0):
        super().__init__()
        self.lambda_ms = lambda_ms
        
    def forward(self, inputs):
        # Expects additional keys: "z1", "z2", "gen_img1", "gen_img2"
        z1, z2 = inputs["z1"], inputs["z2"]
        gen_img1, gen_img2 = inputs["gen_img1"], inputs["gen_img2"]
        img_diff = torch.mean(torch.abs(gen_img1 - gen_img2))
        latent_diff = torch.mean(torch.abs(z1 - z2))
        return self.lambda_ms * img_diff / (latent_diff + 1e-5)

#=============================== New Loss Functions ==============================

class NonSaturatingGeneratorLoss(nn.Module):
    """
    Non-saturating logistic loss for the generator:
        loss = mean( softplus( - D(G(z)) ) )
    """
    def forward(self, inputs):
        return torch.mean(F.softplus(-inputs["disc_fake"]))

class NonSaturatingDiscriminatorLoss(nn.Module):
    """
    Non-saturating logistic loss for the discriminator:
        loss = mean( softplus( - D(real) ) ) + mean( softplus( D(fake) ) )
    """
    def forward(self, inputs):
        loss_real = torch.mean(F.softplus(-inputs["disc_real"]))
        loss_fake = torch.mean(F.softplus(inputs["disc_fake"]))
        return loss_real + loss_fake

class R1Regularization(nn.Module):
    """
    R1 regularization computed on real images:
        R1 = lambda_r1 * E[||grad D(real)||^2]
    """
    def __init__(self, lambda_r1=10.0, device='cuda'):
        super().__init__()
        self.lambda_r1 = lambda_r1
        self.device = device

    def forward(self, inputs):
        discriminator = inputs["discriminator"]
        real_images = inputs["real_images"]
        real_images.requires_grad_(True)
        real_out = discriminator(real_images)
        grad_outputs = torch.ones_like(real_out, device=self.device)
        gradients = torch.autograd.grad(
            outputs=real_out,
            inputs=real_images,
            grad_outputs=grad_outputs,
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        gradients = gradients.view(real_images.size(0), -1)
        gradient_norm = gradients.norm(2, dim=1)
        return self.lambda_r1 * ((gradient_norm - 1) ** 2).mean()

#=============================== Loss Wrapper ==============================

class LossWrapper(nn.Module):
    """
    Wrapper to combine multiple loss functions.
    Each loss function must accept a unified inputs dictionary and return a scalar.
    """
    def __init__(self, loss_functions, weights):
        """
        loss_functions: list of nn.Module loss functions.
        weights: list of scalars (one per loss function).
        """
        super().__init__()
        assert len(loss_functions) == len(weights), "Mismatch between number of losses and weights."
        self.loss_functions = nn.ModuleList(loss_functions)
        self.weights = weights

    def forward(self, inputs):
        return sum(w * loss_fn(inputs) for loss_fn, w in zip(self.loss_functions, self.weights))

