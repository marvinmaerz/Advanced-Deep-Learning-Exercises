import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch import nn
from torch.optim import AdamW
from torchvision.transforms import Compose, ToTensor, Lambda, ToPILImage, CenterCrop, Resize
from torchvision import datasets, transforms
from tqdm import tqdm
import numpy as np
from pathlib import Path
import os

from ex02_model import Unet
from ex02_diffusion import Diffusion, linear_beta_schedule
from torchvision.utils import save_image

import argparse


def parse_args():
    parser = argparse.ArgumentParser(description='Train a neural network to diffuse images')
    parser.add_argument('--batch_size', type=int, default=64, help='input batch size for training (default: 64)')
    parser.add_argument('--timesteps', type=int, default=100, help='number of timesteps for diffusion model (default: 100)')
    parser.add_argument('--epochs', type=int, default=5, help='number of epochs to train (default: 5)')
    parser.add_argument('--lr', type=float, default=0.003, help='learning rate (default: 0.003)')
    # parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum (default: 0.9)')
    parser.add_argument('--no_cuda', action='store_true', default=False, help='disables CUDA training')
    # parser.add_argument('--seed', type=int, default=1, help='random seed (default: 1)')
    parser.add_argument('--log_interval', type=int, default=100, help='how many batches to wait before logging training status')
    parser.add_argument('--save_model', action='store_true', default=False, help='For Saving the current Model')
    parser.add_argument('--run_name', type=str, default="DDPM")
    parser.add_argument('--dry_run', action='store_true', default=False, help='quickly check a single pass')
    return parser.parse_args()


def sample_and_save_images(n_images, diffusor, model: nn.Module, device, store_path):
    # TODO: Implement - adapt code and method signature as needed
    model.eval()
    images = diffusor.sample(model, diffusor.img_size, n_images)

    for i, image in enumerate(images):
        pass  # TODO



@torch.no_grad()
def test(model: nn.Module, testloader: DataLoader, diffusor, device, args, dataset_type: str = "val"):
    # TODO (2.2): implement testing functionality, including generation of stored images.
    # TODO: Implement - adapt code and method signature as needed
    model.eval()

    samples_processed = 0
    timesteps = diffusor.timesteps

    test_loss = 0

    pbar = tqdm(testloader)
    for step, (images, labels) in enumerate(pbar):
        images = images.to(device)
        t = torch.randint(0, timesteps, (len(images), ), device=device).long()
        loss = diffusor.p_losses(model, images, t, loss_type="l2")
        test_loss += loss.item() * len(images)  # weigh each loss by its batch length
        samples_processed += len(images)

        if args.dry_run:
            break

    test_loss /= samples_processed

    print(f"Loss on {dataset_type} dataset: {test_loss:.4f}")
    return test_loss


def train(model: nn.Module, trainloader, optimizer, diffusor, epoch, device, args):
    model.train()
    batch_size = args.batch_size
    timesteps = args.timesteps

    pbar = tqdm(trainloader)
    for step, (images, labels) in enumerate(pbar):

        images = images.to(device)
        optimizer.zero_grad()

        # Algorithm 1 line 3: sample t uniformly for every example in the batch
        t = torch.randint(0, timesteps, (len(images),), device=device).long()  # len(images) = batch size
        loss = diffusor.p_losses(model, images, t, loss_type="l2")

        loss.backward()
        optimizer.step()

        if step % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, step * len(images), len(trainloader.dataset),
                100. * step / len(trainloader), loss.item()))
        if args.dry_run:
            break


def run(args):
    timesteps = args.timesteps
    image_size = 32  # TODO (2.5): Adapt to new dataset
    channels = 3
    epochs = args.epochs
    batch_size = args.batch_size
    device = "cuda" if not args.no_cuda and torch.cuda.is_available() else "cpu"

    model = Unet(dim=image_size, channels=channels, dim_mults=(1, 2, 4,)).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr)

    my_scheduler = lambda x: linear_beta_schedule(0.0001, 0.02, x)
    diffusor = Diffusion(timesteps, my_scheduler, image_size, device)

    # define image transformations (e.g. using torchvision)
    transform = Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),    # turn into torch Tensor of shape CHW, divide by 255
        transforms.Lambda(lambda t: (t * 2) - 1)   # scale data to [-1, 1] to aid diffusion process
    ])
    reverse_transform = Compose([
        Lambda(lambda t: (t.clamp(-1, 1) + 1) / 2),
        Lambda(lambda t: t.permute(1, 2, 0)),  # CHW to HWC
        Lambda(lambda t: t * 255.),
        Lambda(lambda t: t.numpy().astype(np.uint8)),
        ToPILImage(),
    ])

    dataset_path = 'C:/dev/adl/ds-cifar10/'
    dataset = datasets.CIFAR10(dataset_path, download=True, train=True, transform=transform)
    trainset, valset = torch.utils.data.random_split(dataset, [int(len(dataset) * 0.9), len(dataset) - int(len(dataset) * 0.9)])  # train: 90%, val: 10%
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    valloader = DataLoader(valset, batch_size=batch_size, shuffle=False)

    # Download and load the test data
    testset = datasets.CIFAR10(dataset_path, download=True, train=False, transform=transform)
    testloader = DataLoader(testset, batch_size=int(batch_size/2), shuffle=True)

    for epoch in range(epochs):
        train(model, trainloader, optimizer, diffusor, epoch, device, args)
        test(model, valloader, diffusor, device, args, "val")

    test(model, testloader, diffusor, device, args, "test")

    save_path = Path("gen/")
    save_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(f"checkpoints/{args.run_name}")
    checkpoint_path.mkdir(parents=True, exist_ok=True)
    n_images = 8
    sample_and_save_images(n_images, diffusor, model, device, save_path)
    if args.save_model:
        torch.save(model.state_dict(), checkpoint_path / "ckpt.pt")


if __name__ == '__main__':
    args = parse_args()
    # TODO (2.2): Add visualization capabilities
    run(args)
