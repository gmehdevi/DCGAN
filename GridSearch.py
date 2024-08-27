from DCGAN import DCGAN, TiffDataset, save_img
import itertools
from configparser import ConfigParser
from torchvision import transforms
import torch

image_size = 256

nc = 4

dataroot = "/home/pheuw/SpaceTrees/snimky_patch_256_v8_hm_prekryv_05_png"

param_grid = {
    'nz': [50,100, 200, 300],
    'ngf': [64, 128, 256],
    'ndf': [8, 16, 32, 64],
    'lr': [0.0001, 0.0002],
    'batch_size': [16, 32, 64],
    'num_epochs': [5, 10, 20]
}




def SaveParams(params, config):
    for param in params:
        config.set('params', param, str(params[param]))

    with open(f"{params['nz']}_{params['ngf']}_{params['ndf']}_{params['lr']}_{params['batch_size']}_{params['num_epochs']}.ini", 'w') as configfile:
        config.write(configfile)


'''
TODO:
Continually check for generator and discriminator losses such that the D_loss is decreasing and the G_loss is increasing.
After a certain number of epochs, or threshold decide to interrupt the training.
'''
def main():
    product = list(itertools.product(*(param_grid[param] for param in param_grid)))

    results = []

    dataset =   TiffDataset(root=dataroot,
                            transform=transforms.Compose([
                                transforms.Resize(image_size),
                                transforms.CenterCrop(image_size),
                                transforms.Normalize([0.5]*nc, [0.5]*nc),
                            ]))


    for params in product:
        nz, ngf, ndf, lr, batch_size, num_epochs = params
        
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                        shuffle=True, num_workers=6)

        print(f"Training with nz={nz}, ngf={ngf}, ndf={ndf}, lr={lr}, batch_size={batch_size}, num_epochs={num_epochs}")
        
        dcgan = DCGAN(
            dataset,
            dataloader,
            image_size,
            nz,
            ngf,
            ndf,
            nc,
            lr,
        )
        
        dcgan.train(num_epochs)

        dcgan.save(f"{nz}_{ngf}_{ndf}_{lr}_{batch_size}_{num_epochs}")

        SaveParams({
            'nz': nz,
            'ngf': ngf,
            'ndf': ndf,
            'lr': lr,
            'batch_size': batch_size,
            'num_epochs': num_epochs
        }, ConfigParser())


if __name__ == '__main__':
    main()