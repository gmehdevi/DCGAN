import os
import numpy as np
import torch
from torch.utils.data import Dataset
import rasterio
from PIL import Image
import torchvision.transforms as transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import math
import numpy as np
import torchvision.transforms.functional as F

def random_rotate_preserve(image, max_angle=30, output_size=(256, 256)):

    _, H, W = image.shape
    
    angle = np.random.uniform(-max_angle, max_angle)
    theta = abs(angle)
    
    scale_factor_w = (W * math.cos(math.radians(theta)) + H * math.sin(math.radians(theta))) / W
    scale_factor_h = (H * math.cos(math.radians(theta)) + W * math.sin(math.radians(theta))) / H
    scale_factor = max(scale_factor_w, scale_factor_h)
    
    new_H = int(math.ceil(H * scale_factor))
    new_W = int(math.ceil(W * scale_factor))
    image_resized = F.resize(image, (new_H, new_W))
    
    image_rotated = F.rotate(image_resized, angle, expand=False)
    
    image_cropped = F.center_crop(image_rotated, (H, W))
    
    final_image = F.resize(image_cropped, output_size)
    
    return final_image

class TiffDataset(Dataset):
    '''
    A custom Dataset class for loading Tiff and PNG images.
    '''
    def __init__(self, root, transform=None):
        self.root_dir = root
        self.transform = transform
        self.image_paths = []
        self.extension = None

        # Check if images were found
        if not os.path.exists(root):
            raise ValueError(f"Directory {root} does not exist")
        if len(os.listdir(root)) == 0:
            raise ValueError(f"No images found in {root}")

        for root, _, files in os.walk(root):
            for file in files:
                if file.endswith('.tif') or file.endswith('.tiff') or file.endswith('.png'):
                    self.image_paths.append((os.path.join(root, file)))

        self.extension = self.image_paths[0].split('.')[-1]

        # Checks for images which have nodata values and removes them
        print(f"Checking for nodata values in images")
        count = 0
        total = len(self.image_paths)
        for img_path in self.image_paths:
            if img_path.endswith(('.tif', '.tiff')):
                with rasterio.open(img_path) as src:
                    nodata = 0
                    image = src.read()
                    #if 4 channel tif
                    if image.shape[0] == 4:
                        if np.any(image[[0, 1, 2]] == nodata):
                            print(f"Removing image {img_path}")
                            self.image_paths.remove(img_path)
                            count += 1
                    if image.shape[0] == 7:
                        if np.any(image[[1, 2, 3]] == nodata):
                            print(f"Removing image {img_path}")
                            self.image_paths.remove(img_path)
                            count += 1
                    src.close()
        print(f"Removed {count} images out of {total}")

        # Checks if all images have the same extension and are not corrupted
        # For some reason doesn't exclude all corrupted images
        # Some will pass the check and interrupt the training
        # libs tried: rasterio, PIL, tifffile, skimage, cv2
        # for img_path in self.image_paths:
        #     if img_path.split('.')[-1] != self.extension:
        #         raise ValueError("All images must have the same extension")
        #     try:
        #         if img_path.endswith(('.tif', '.tiff')):
        #             with rasterio.open(img_path) as src:
        #                 _ = src.read()
        #                 src.close()
        #         elif img_path.endswith('.png'):
        #             with Image.open(img_path) as img:
        #                 img.verify()
        #     except Exception as e:
        #         print(f"Removing corrupted image {img_path}: {e}")
        #         self.image_paths.remove(img_path)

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


        # if np.random.rand() > 0.5:
        #     image = random_rotate_preserve(image, max_angle=30, output_size=(256, 256))
        if np.random.rand() > 0.5:
            image = transforms.functional.hflip(image)
        if np.random.rand() > 0.5:
            image = transforms.functional.vflip(image)
        
        # print(f"After|min: {image.min()} max: {image.max()}")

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
    - Combined image of suspected CoastalAerosol, NIR, RedEdge from channels 0, 4, 5 (unsure)
    - Mask in channel 6

    The images are displayed in a grid where each row contains:
    - RGB image
    - Combined image
    - Mask image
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