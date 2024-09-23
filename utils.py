import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy import linalg
import numpy as np
from torchvision.models import inception_v3
from Dataset import visualize_tif_4_channel, visualize_tif_7_channel

def weights_init(m, init_type='normal', init_gain=0.02):
    '''Initialize network weights using either normal or xavier distribution'''
    init = {'normal': nn.init.normal_, 'xavier' : nn.init.xavier_uniform_}[init_type]

    if hasattr(m, 'weight') and m.weight is not None:
        init(m.weight.data, 0.0, init_gain)
    if hasattr(m, 'bias') and m.bias is not None:
        nn.init.constant_(m.bias.data, 0.0)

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
    '''Save a batch of training images in path'''
    images = next(iter(dataloader))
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
