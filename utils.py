import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy import linalg
import numpy as np
from torchvision.models import inception_v3
from Dataset import visualize_tif_4_channel, visualize_tif_7_channel
from LossFunctions import GradientPenalty
import os


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in', nonlinearity='leaky_relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.constant_(m.bias, 0)


def plot_disc_probs(dataloader, history, discriminator, generator, device, params, num_batches=10, save_path=None):
    """Plot discriminator probabilities for real and generated images"""
    real_probs = []
    gen_probs = []
    discriminator.eval()
    generator.eval()
    with torch.no_grad():
        for i, data in enumerate(dataloader):
            if i >= num_batches:
                break
            real = data.to(device)
            real_output = torch.sigmoid(discriminator(real)).mean().item()
            real_probs.append(real_output)

            noise = torch.randn(real.size(0), params['nz'], 1, 1, device=device)
            fake = generator(noise)
            fake_output = torch.sigmoid(discriminator(fake)).mean().item()
            gen_probs.append(fake_output)
    discriminator.train()
    generator.train()

    plt.figure(figsize=(8, 6))
    plt.scatter(range(len(real_probs)), real_probs, color='blue', label='Real Images')
    plt.scatter(range(len(gen_probs)), gen_probs, color='red', label='Generated Images')
    plt.axhline(0.5, color='grey', linestyle='--', linewidth=1)
    plt.xlabel('Batch Index')
    plt.ylabel('Discriminator Probability')
    plt.title('Discriminator Probability Plot')
    plt.legend()
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def plot_history(history, save_path=None):
    """Visualize generator and discriminator loss"""
    plt.figure(figsize=(10,5))
    plt.title("Generator and Discriminator Loss During Training")
    plt.plot(history.get('G_losses', []), label="Generator Loss")
    plt.plot(history.get('D_losses', []), label="Discriminator Loss")
    plt.xlabel("Iterations")
    plt.ylabel("Loss")
    plt.legend()
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def check_dataloader(dataloader):
    '''Check for corrupted images and remove them before training'''
    import rasterio, re
    need_reload = False
    print("Checking dataloader...")
    try:
        for i, data in enumerate(dataloader, 0):
            pass
    except rasterio.errors.RasterioIOError as e:
        match = re.search(r"'(.*?)'", str(e))
        if match:
            img_path = match.group(1)
            print(f"Removing corrupted image: {img_path}")
            os.remove(img_path)
            need_reload = True
    print("Finished checking dataloader")
    return need_reload


def preview_training_batch(dataloader, nc, path='training_sample.png'):
    '''Save a batch of training images to the specified path.'''
    batch = next(iter(dataloader))
    # If the batch is a tuple (base, augmented), take the base images.
    if isinstance(batch, (list, tuple)):
        images = batch[0]
    else:
        images = batch
    if nc == 4:
        plot = visualize_tif_4_channel(images, int(np.floor(np.sqrt(len(images)))))
    elif nc == 7:
        plot = visualize_tif_7_channel(images, int(np.floor(np.sqrt(len(images)))))
    plot.savefig(path)


def fid_score(real_images, generated_images, device, batch_size=50):
    """Compute the Fréchet Inception Distance (FID) score between real and generated images"""
    inception = inception_v3(pretrained=True, transform_input=False).to(device)
    inception.eval()

    def get_features(dataloader):
        features = []
        with torch.no_grad():
            for batch in dataloader:
                batch = batch.to(device)
                batch = nn.functional.interpolate(batch, size=(299, 299), mode='bilinear', align_corners=False)
                preds = inception(batch)
                features.append(preds.cpu().numpy())
        return np.concatenate(features, axis=0)

    real_features = get_features(real_images)
    gen_features = get_features(generated_images)

    mu1, sigma1 = real_features.mean(axis=0), np.cov(real_features, rowvar=False)
    mu2, sigma2 = gen_features.mean(axis=0), np.cov(gen_features, rowvar=False)

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return fid

def inception_score(images, device, batch_size=50, splits=10):
    """Compute the Inception Score which measures the quality and diversity of generated images"""
    inception = inception_v3(pretrained=True, transform_input=False).to(device)
    inception.eval()

    preds = []
    with torch.no_grad():
        for batch in images:
            batch = batch.to(device)
            batch = nn.functional.interpolate(batch, size=(299, 299), mode='bilinear', align_corners=False)
            pred = nn.functional.softmax(inception(batch), dim=1)
            preds.append(pred.cpu().numpy())
    preds = np.concatenate(preds, axis=0)

    split_scores = []
    N = preds.shape[0]
    split_size = N // splits
    for k in range(splits):
        part = preds[k * split_size : (k + 1) * split_size, :]
        py = np.mean(part, axis=0)
        scores = []
        for i in range(part.shape[0]):
            pyx = part[i, :]
            scores.append(linalg.entropy(pyx, py))
        split_scores.append(np.exp(np.mean(scores)))
    return np.mean(split_scores)


def wasserstein_distance_metric(inputs_dict):
    """
    Compute a Wasserstein distance–like metric.
    """
    return inputs_dict['disc_out_real'].mean().item() - inputs_dict['disc_out_fake'].mean().item()

def gradient_penalty_metric(inputs_dict):
    """
    Return the gradient penalty value if it has been computed and cached;
    otherwise return 0 (since the loss function is already responsible for computing GP).
    """
    return inputs_dict.get('cached_metrics', {}).get('gradient_penalty', 0.0)

def grad_norm_metric(inputs_dict):
    """
    Compute the average L2 norm of the discriminator's gradients.
    """
    total_norm = 0.0
    count = 0
    for p in inputs_dict['discriminator'].parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item() ** 2
            count += 1
    return (total_norm ** 0.5) / count if count > 0 else 0.0

metrics_dict = {
    'Wd': wasserstein_distance_metric,
    'gp': gradient_penalty_metric,
    'grad_norm': grad_norm_metric,
}

def auto_detect_metric_key(D_loss_fn):
    """
    Auto-detect a metric key based on the D_loss_fn.
    If the loss functions include a Wasserstein loss, return 'Wd';
    if they include a gradient penalty, return 'gradient_penalty';
    else return None.
    """
    if hasattr(D_loss_fn, "loss_functions"):
        for lf in D_loss_fn.loss_functions:
            if lf.__class__.__name__.startswith("Wasserstein"):
                return "Wd"
            elif isinstance(lf, GradientPenalty):
                return "gradient_penalty"
    else:
        if D_loss_fn.__class__.__name__.startswith("Wasserstein"):
            return "Wd"
        elif isinstance(D_loss_fn, GradientPenalty):
            return "gradient_penalty"
    return None
