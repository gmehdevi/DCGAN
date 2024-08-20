import rasterio as rio
import numpy as np
import os
import numpy as np
from PIL import Image

images_folder = '/home/pheuw/SpaceTrees/snimky_patch_256_v8_hm_prekryv_05'

mask_folder = '/home/pheuw/SpaceTrees/maska_patch_256_v8_hm_prekryv_05'

output_image_folder_7_channel = '/home/pheuw/SpaceTrees/snimky_s_mask_patch_256_v8_hm_prekryv_05_7_channel'

output_image_folder_4_channel = '/home/pheuw/SpaceTrees/snimky_s_mask_patch_256_v8_hm_prekryv_05_4_channel'

def save_combined_RGB_image_mask(image_path, mask_path, output_path):
    '''
    Saves a combined image with the mask as the last channel in a numpy array to output_path as a .tif file.
    The image is first reduced to 3 channels by taking the RGB channels in 4,3,2 order.
    The array has the following shape: (bands, height, width)
    '''
    if image_path.endswith(".tif"):
        with rio.open(image_path) as src:
            image = src.read()
            meta = src.meta
    
    image = image[[3, 2, 1], :, :]
    
    if mask_path.endswith(".tif"):
        with rio.open(mask_path) as src:
            mask = src.read(1)
    
    # Append the mask as the last channel
    combined = np.append(image, mask[np.newaxis, :, :], axis=0)
    
    # Update metadata
    meta['count'] = combined.shape[0]

    # Save the combined image
    print(f"Saving {output_path}")
    with rio.open(output_path, 'w', **meta) as dst:
        dst.write(combined)


# For 7 channel dataset
'''
The 7 channels of the tif file are:
1. Coastal aerosol
2. Blue
3. Green
4. Red
5. Vegetation red edge
6. NIR
7. Mask
'''
def save_combined_image_mask(image_path, mask_path, output_path):
    '''
    Saves a combined image with the mask as the last channel in a numpy array to output_path as a .tif file.
    The array has the following shape: (bands, height, width)
    '''
    if image_path.endswith(".tif"):
        with rio.open(image_path) as src:
            image = src.read()
            meta = src.meta

    if mask_path.endswith(".tif"):
        with rio.open(mask_path) as src:
            mask = src.read(1)

    # Needs to be of shape (bands, height, width)
    combined = np.append(image, mask[np.newaxis, :, :], axis=0)
    
    # Update metadata
    meta['count'] = combined.shape[0]
    
    # Save the combined image
    # output_path = os.path.join(output_path, image_filename)
    print(f"Saving {output_path}")
    with rio.open(output_path, 'w', **meta) as dst:
        dst.write(combined)



def process_and_save_channels(image_path, mask_path, rgbm_channel_path, seven_channel_path):
    '''
    Opens image and mask once to save the RGB reduced image and mask as 4 channel image
    and the original image and mask as 7 channel image in their respective output folders
    '''
    if image_path.endswith(".tif"):
        with rio.open(image_path) as src:
            image = src.read()
            meta = src.meta
    
    
    # Reduce to RGB located in bands number 4, 3, 2
    rgb_image = image[[3, 2, 1], :, :]

    if mask_path.endswith(".tif"):
        with rio.open(mask_path) as src:
            mask = src.read(1)
    
    rgbm_image = np.append(rgb_image, mask[np.newaxis, :, :], axis=0)
    seven_channel_image = np.append(image, mask[np.newaxis, :, :], axis=0)
    
    meta['count'] = rgbm_image.shape[0]
    
    print(f'Saving {rgbm_channel_path}')
    with rio.open(rgbm_channel_path, 'w', **meta) as dst:
        dst.write(rgbm_image)

    meta['count'] = seven_channel_image.shape[0]

    print(f'Saving {seven_channel_path}')
    with rio.open(seven_channel_path, 'w', **meta) as dst:
        dst.write(seven_channel_image)


def convert_6_channel_to_png(image_path, output_path):
    '''
    Converts a 6 channel image to a 3 channel image by taking the RGB channels in 4,3,2 order.
    The image is saved as a .png file.
    '''
    try:
        if image_path.endswith(".tif"):
            with rio.open(image_path) as src:
                image = src.read()
                meta = src.meta
    except:
        print(f"Error reading {image_path}")
        return
    
    if meta['count'] != 6:
        print(f"Image {image_path} does not have 6 channels")
        return
    
    image = image[[3, 2, 1], :, :]
    
    # Normalize the image to 0-255
    image = (image - image.min()) / (image.max() - image.min()) * 255
    image = image.astype(np.uint8)
    
    # Convert to PIL image
    image = Image.fromarray(np.moveaxis(image, 0, -1))
    
    output_path = output_path.replace(".tif", ".png")
    
    print(f"Saving {output_path}")
    image.save(output_path)

def save_dir_to_png(input_dir, output_dir):
    '''
    Converts all .tif files in input_dir to .png files in output_dir
    '''
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    for image_filename in os.listdir(input_dir):
        if image_filename.endswith(".tif"):
            image_path = os.path.join(input_dir, image_filename)
            output_path = os.path.join(output_dir, image_filename)
            convert_6_channel_to_png(image_path, output_path)

    #check for integrity and remove if corrupted
    for image_filename in os.listdir(output_dir):
        image_path = os.path.join(output_dir, image_filename)
        try:
            Image.open(image_path).verify()
        except:
            print(f"Removing corrupted image {image_path}")
            os.remove(image_path)



if __name__ == "__main__":
    if not os.path.exists(output_image_folder_7_channel):
        os.makedirs(output_image_folder_7_channel)
    
    if not os.path.exists(output_image_folder_4_channel):
        os.makedirs(output_image_folder_4_channel)
    
    for image_filename in os.listdir(images_folder):
        if image_filename.endswith(".tif"):
            image_path = os.path.join(images_folder, image_filename)
            mask_filename = image_filename.split(".tif")[0] + "_mask.tif"
            mask_path = os.path.join(mask_folder, mask_filename)
            rgbm_channel_path = os.path.join(output_image_folder_4_channel, image_filename)
            seven_channel_path = os.path.join(output_image_folder_7_channel, image_filename)

            try:
                # process_and_save_channels(image_path, mask_path, rgbm_channel_path, seven_channel_path)
                save_combined_image_mask(image_path, mask_path, seven_channel_path)
            except Exception as e:
                print(f"Error processing {image_filename}: {e}")
            continue

    