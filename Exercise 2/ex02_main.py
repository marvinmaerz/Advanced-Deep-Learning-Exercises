import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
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


def sample_and_save_images(n_images, diffusor, model, device, store_path):
    # TODO: Implement - adapt code and method signature as needed
    os.makedirs(store_path, exist_ok=True)
    model.eval()
    imgs = diffusor.sample(model, diffusor.img_size, batch_size=n_images, channels=model.channels)  # list x_{T-1}, ..., x_0
    model.train()

    # final generated images x_0 as one grid
    save_image(to_unit(imgs[-1]), os.path.join(store_path, "samples.png"), nrow=n_images)
    # visualizations of the generation process (reuse the same sampling run, sampling is expensive)
    plot_generation_process(imgs, store_path, n_rows=min(4, n_images))
    save_generation_gif(imgs, store_path)
    return imgs


def test(model, testloader, diffusor, device, args):
    # TODO: Implement - adapt code and method signature as needed
    model.eval()
    total_loss, n = 0.0, 0
    with torch.no_grad():
        for images, labels in tqdm(testloader):     # progress bar
            images = images.to(device)
            t = torch.randint(0, args.timesteps, (len(images),), device=device).long()
            loss = diffusor.p_losses(model, images, t, loss_type="l2")
            total_loss += loss.item() * len(images) # because loss returns the average over one batch
            n += len(images)
            if args.dry_run:
                break
    model.train()
    avg = total_loss / n
    print(f"Test/val loss: {avg:.6f}")
    return avg

def train(model, trainloader, optimizer, diffusor, epoch, device, args):
    batch_size = args.batch_size
    timesteps = args.timesteps

    pbar = tqdm(trainloader)
    for step, (images, labels) in enumerate(pbar):

        images = images.to(device)
        optimizer.zero_grad()

        # Algorithm 1 line 3: sample t uniformly for every example in the batch
        t = torch.randint(0, timesteps, (len(images),), device=device).long()
        loss = diffusor.p_losses(model, images, t, loss_type="l2")

        loss.backward()
        optimizer.step()

        if step % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, step * len(images), len(trainloader.dataset),
                100. * step / len(trainloader), loss.item()))
        if args.dry_run:
            break


# NOTE: commented out - this second skeleton stub would shadow test(model, testloader, diffusor, device, args) above
# def test(args):
#     # TODO (2.2): implement testing functionality, including generation of stored images.
#     pass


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

    dataset = datasets.CIFAR10('/proj/aimi-adl/CIFAR10/', download=True, train=True, transform=transform)
    trainset, valset = torch.utils.data.random_split(dataset, [int(len(dataset) * 0.9), len(dataset) - int(len(dataset) * 0.9)])
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    valloader = DataLoader(valset, batch_size=batch_size, shuffle=False)

    # Download and load the test data
    testset = datasets.CIFAR10('/proj/aimi-adl/CIFAR10/', download=True, train=False, transform=transform)
    testloader = DataLoader(testset, batch_size=int(batch_size/2), shuffle=True)

    for epoch in range(epochs):
        train(model, trainloader, optimizer, diffusor, epoch, device, args)
        test(model, valloader, diffusor, device, args)

    test(model, testloader, diffusor, device, args)

    save_path = os.path.join("results", args.run_name)  # TODO: Adapt to your needs
    n_images = 8
    sample_and_save_images(n_images, diffusor, model, device, save_path)
    # forward (noising) process on a few real test images
    x0 = next(iter(testloader))[0][:4].to(device)
    plot_forward_process(diffusor, x0, save_path)
    # no write access to /proj/aimi-adl/models on the CIP machines -> store checkpoints locally
    model_path = os.path.join("models", args.run_name)
    os.makedirs(model_path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(model_path, f"ckpt.pt"))

reverse_transform = Compose([
    Lambda(lambda t: (t.clamp(-1, 1) + 1) / 2),
    Lambda(lambda t: t.permute(1, 2, 0)),  # CHW to HWC
    Lambda(lambda t: t * 255.),
    Lambda(lambda t: t.numpy().astype(np.uint8)),
    ToPILImage(),
])

def to_unit(x):
  # map images from [-1, 1] (model space) to [0, 1] (what save_image expects)
  return (x.clamp(-1, 1) + 1) / 2

def plot_generation_process(imgs, store_path, n_steps=10, n_rows=4):
  idx = torch.linspace(0, len(imgs) - 1, n_steps).long()           # evenly spaced steps, incl. last (x_0)
  steps = torch.stack([imgs[i][:n_rows] for i in idx])              # (n_steps, n_rows, C, H, W)
  grid = steps.transpose(0, 1).reshape(-1, *steps.shape[2:])        # row-major: (n_rows*n_steps, C, H, W)
  save_image(to_unit(grid), os.path.join(store_path, "generation_process.png"), nrow=n_steps)

def plot_forward_process(diffusor, x0, store_path, ts=(0, 10, 25, 50, 75, 99)):
  cols = []
  ts = sorted({min(t_val, diffusor.timesteps - 1) for t_val in ts})  # stay inside the precomputed tables
  for t_val in ts:
      t = torch.full((len(x0),), t_val, dtype=torch.long, device=x0.device)
      cols.append(diffusor.q_sample(x0, t).cpu())                   # each (B, C, H, W)
  steps = torch.stack(cols)                                         # (n_ts, B, C, H, W)
  grid = steps.transpose(0, 1).reshape(-1, *steps.shape[2:])
  save_image(to_unit(grid), os.path.join(store_path, "forward_process.png"), nrow=len(ts))

def save_generation_gif(imgs, store_path, sample_idx=0, every=2, hold_last=20):
  frames = [reverse_transform(step[sample_idx]) for step in imgs[::every]]   # PIL images
  frames += [reverse_transform(imgs[-1][sample_idx])] * hold_last            # pause on the final image
  frames = [f.resize((128, 128)) for f in frames]                            # 32x32 is tiny to view
  frames[0].save(os.path.join(store_path, "generation.gif"),
                 save_all=True, append_images=frames[1:], duration=60, loop=0)

if __name__ == '__main__':
    args = parse_args()
    # TODO (2.2): Add visualization capabilities
    run(args)
