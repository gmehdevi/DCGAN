import os
import numpy as np
import torch
from torch.utils.data import Dataset
import rasterio
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt


class TiffDataset(Dataset):
    '''
    A custom Dataset class for loading Tiff and PNG images.
    '''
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

        # Check if all images have the same extension and are not corrupted
        for img_path in self.image_paths:
            if img_path.split('.')[-1] != self.extension:
                raise ValueError("All images must have the same extension")
            try:
                if img_path.endswith(('.tif', '.tiff')):
                    with rasterio.open(img_path) as src:
                        image = src.read()
                elif img_path.endswith('.png'):
                    with Image.open(img_path) as img:
                        img.verify()
            except Exception as e:
                print(f"Removing corrupted image {img_path}: {e}")
                self.image_paths.remove(img_path)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_path = self.image_paths[idx]

        if img_path.endswith(('.tif', '.tiff')):
            with rasterio.open(img_path) as src:
                image = src.read()
                image = image.astype(np.float32)
                image = np.moveaxis(image, 0, -1)
        else:
            image = Image.open(img_path)
            image = np.array(image)

        image = transforms.functional.to_tensor(image)

        if self.transform:
            image = self.transform(image)

        return image
    
############################# Visualization Utils ########################################    

def save_img(tensor, path):
    img_numpy = tensor.cpu().numpy()

    img_numpy = (img_numpy + 1) / 2.0
    
    img_numpy = (img_numpy * 255).astype(np.uint8)
    
    img_numpy = np.transpose(img_numpy, (1, 2, 0))
    
    if path.endswith('.png'):
        plt.imsave(path, img_numpy)
    elif path.endswith('.tif'):
        tiff.imwrite(path, img_numpy)


def visualize_tif_4_channel(imgs, size):
    '''
    This function visualizes a grid of 4-channel images where the first image is the 3 channel RGB
    and the second image is the 4th channel grayscale mask.
    The function returns the plot

    Args:
    - imgs (tensor): A tensor of shape (N, 4, 256, 256), where N is the number of images.
    - size (number): The size of the grid (size x size) to display the images.

    Returns:
    - fig: The Matplotlib figure containing the grid of images.
    '''
    num_imgs = size * size
    imgs = imgs[:num_imgs]

    # Normalize the images from [-1, 1] to [0, 1]
    imgs = (imgs + 1) / 2

    fig, axes = plt.subplots(size, size * 2, figsize=(size * 4, size * 4))
    axes = axes.flatten()
    
    for i, img in enumerate(imgs):
        # Separate the RGB channels and the mask
        rgb = img[:3].cpu().numpy().transpose(1, 2, 0)
        mask = img[3].cpu().numpy()

        ax_rgb = axes[i * 2]
        ax_rgb.imshow(rgb)
        ax_rgb.axis('off')

        ax_mask = axes[i * 2 + 1]
        ax_mask.imshow(mask, cmap='gray')
        ax_mask.axis('off')

    plt.tight_layout()
    plt.close(fig)
    return fig


def visualize_tif_7_channel(imgs, size):
    '''
    This function visualizes a grid of 7-channel images. The visualization shows:
    - RGB components in channels 3, 2, 1
    - Combined image of suspected NIR, NDVI, NDWI from channels 0, 4, 5 (unsure)
    - Mask in channel 6

    The images are displayed in a grid where each row contains:
    - RGB image
    - Combined NIR/NDVI/NDWI image
    - Mask image

    Args:
    - imgs (tensor): A tensor of shape (N, 7, 256, 256), where N is the number of images.
    - size (number): The size of the grid (size x size) to display the images.

    Returns:
    - fig: The Matplotlib figure containing the grid of images.
    '''
    num_imgs = size * size
    imgs = imgs[:num_imgs]

    imgs = (imgs + 1) / 2

    fig, axes = plt.subplots(size, size * 3, figsize=(size * 6, size * 4))
    axes = axes.flatten()

    for i, img in enumerate(imgs):
        rgb = img[1:4].cpu().numpy().transpose(1, 2, 0)
        nir = img[0].cpu().numpy()
        ndvi = img[4].cpu().numpy()
        ndwi = img[5].cpu().numpy()
        mask = img[6].cpu().numpy()

        combined_image = np.stack([nir, ndvi, ndwi], axis=-1)

        ax_rgb = axes[i * 3]
        ax_rgb.imshow(rgb)
        ax_rgb.axis('off')

        ax_combined = axes[i * 3 + 1]
        ax_combined.imshow(combined_image)
        ax_combined.axis('off')

        ax_mask = axes[i * 3 + 2]
        ax_mask.imshow(mask, cmap='gray')
        ax_mask.axis('off')

    plt.tight_layout()
    plt.close(fig)
    return fig
