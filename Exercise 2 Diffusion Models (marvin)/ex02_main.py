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
import csv
import json
import matplotlib.pyplot as plt

from ex02_model import Unet
from ex02_diffusion import Diffusion, linear_beta_schedule, cosine_beta_schedule, sigmoid_beta_schedule
from torchvision.utils import save_image

import argparse

# beta range of Ho et al., chosen for T = 1000 timesteps
BETA_START, BETA_END = 0.0001, 0.02


def parse_args(argv=None):
    """Parses argv, or the command line if argv is None (argv is used by ex02_sample.py)."""
    parser = argparse.ArgumentParser(description='Train a neural network to diffuse images')
    parser.add_argument('--batch_size', type=int, default=64, help='input batch size for training (default: 64)')
    parser.add_argument('--timesteps', type=int, default=100, help='number of timesteps for diffusion model (default: 100)')
    parser.add_argument('--epochs', type=int, default=5, help='number of epochs to train (default: 5)')
    parser.add_argument('--lr', type=float, default=2e-4, help='learning rate (default: 2e-4)')
    # parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum (default: 0.9)')
    parser.add_argument('--no_cuda', action='store_true', default=False, help='disables CUDA training')
    # parser.add_argument('--seed', type=int, default=1, help='random seed (default: 1)')
    parser.add_argument('--log_interval', type=int, default=100, help='how many batches to wait before logging training status')
    parser.add_argument('--save-model', action='store_true', default=False, help='For Saving the current Model')
    parser.add_argument('--run_name', type=str, default="DDPM")
    parser.add_argument('--dry_run', action='store_true', default=False, help='quickly check a single pass')
    # ex2.4: classifier-free guidance
    parser.add_argument('--cfg', action='store_true', default=False, help='train a class-conditional model with classifier-free guidance')
    parser.add_argument('--p_uncond', type=float, default=0.1, help='probability of replacing the class label with the null token during training (default: 0.1)')
    parser.add_argument('--w', type=float, nargs='+', default=[0.0, 1.0, 3.0], help='guidance weights used for sampling with --cfg (default: 0 1 3)')
    # ex2.3: beta schedule
    parser.add_argument('--schedule', choices=['linear', 'cosine', 'sigmoid'], default='linear', help='beta schedule (default: linear)')
    parser.add_argument('--s_limit', type=float, default=6.0, help='sigmoid schedule samples the sigmoid on [-s_limit, s_limit] (default: 6)')
    # checkpoints
    parser.add_argument('--load_ckpt', type=str, default=None, help='path to a model checkpoint to start from')
    parser.add_argument('--sample_only', action='store_true', default=False, help='skip training and testing, only sample from --load_ckpt')
    args = parser.parse_args(argv)
    if args.sample_only and args.load_ckpt is None:
        parser.error("--sample_only requires --load_ckpt")
    return args


def get_noise_schedule(name: str, timesteps: int, s_limit: float = 6.0):
    """
    Returns the function T -> betas (shape [T]) that the Diffusion class expects.
    The linear and sigmoid beta range is scaled by 1000/T (as in the code of Nichol & Dhariwal), so the total amount
    of noise, and thus alpha_bar_T ~ 0 (pure noise at t = T), does not depend on the number of timesteps.
    The cosine schedule is defined via t/T and needs no scaling.
    """
    if name == "cosine":
        return cosine_beta_schedule
    scale = 1000 / timesteps
    beta_start, beta_end = scale * BETA_START, scale * BETA_END
    if beta_end >= 1:
        raise ValueError(f"Too few timesteps ({timesteps}) for the {name} schedule: scaled beta_end = {beta_end:.3f} >= 1")
    if name == "linear":
        return lambda T: linear_beta_schedule(beta_start, beta_end, T)
    if name == "sigmoid":
        return lambda T: sigmoid_beta_schedule(beta_start, beta_end, T, s_limit=s_limit)
    raise ValueError(f"Unknown schedule: {name}")


def load_checkpoint(model: nn.Module, ckpt_path, args, device):
    """
    Loads the model weights from ckpt_path. If the checkpoint folder contains the args.json of its training run,
    first checks that the settings the weights depend on match the current arguments: a different T or schedule
    would not raise an error, but silently produce bad samples.
    """
    ckpt_path = Path(ckpt_path)
    config_path = ckpt_path.parent / "args.json"
    if config_path.exists():
        saved = json.loads(config_path.read_text())
        keys = ["timesteps", "schedule", "cfg"] + (["s_limit"] if args.schedule == "sigmoid" else [])
        mismatches = [f"{k}: checkpoint {saved[k]}, now {getattr(args, k)}" for k in keys if k in saved and saved[k] != getattr(args, k)]
        if mismatches:
            raise ValueError(f"Arguments do not match the training run of the checkpoint ({config_path}): " + "; ".join(mismatches))
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    print(f"Loaded checkpoint {ckpt_path}")


def sample_and_save_images(n_images, diffusor, model: nn.Module, device, store_path, reverse_transform,
                           class_names=None, ws=(0.0,), seed=0):
    """
    Generates images and saves them as one labeled grid.
    Without class names: one row with n_images unconditional samples.
    With class names (classifier-free guidance): one column per class and one row per guidance weight w.
    Each row starts from the same random seed, so differences between rows come from w only.
    Args:
        n_images: Number of unconditional images, ignored if class_names is given
        reverse_transform: Transformation from model output [C,H,W] in [-1, 1] to a PIL image
        class_names: Names of the classes, or None for unconditional sampling
        ws: Guidance weights, only used if class_names is given
        seed: Random seed for the sampling noise
    """
    model.eval()
    if class_names is None:
        torch.manual_seed(seed)
        rows = [diffusor.sample(model, diffusor.img_size, n_images)]
        row_labels = ["unconditional"]
    else:
        y = torch.arange(len(class_names), device=device)  # one image per class
        rows = []
        for w in ws:
            torch.manual_seed(seed)  # same starting noise x_T and same z for every w
            rows.append(diffusor.sample(model, diffusor.img_size, y=y, w=w))
        row_labels = [f"w = {w:g}" for w in ws]

    n_rows, n_cols = len(rows), len(rows[0])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.2 * n_cols, 1.3 * n_rows), squeeze=False)
    for r, (images, row_label) in enumerate(zip(rows, row_labels)):
        for c, image in enumerate(images):
            ax = axes[r, c]
            ax.imshow(reverse_transform(image.cpu()))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0 and class_names is not None:
                ax.set_title(class_names[c], fontsize=8)
            if c == 0:
                ax.set_ylabel(row_label, fontsize=8)
    fig.tight_layout()
    file_name = "samples_uncond.png" if class_names is None else "samples_w" + "_".join(f"{w:g}" for w in ws) + ".png"
    file_path = Path(store_path) / file_name
    fig.savefig(file_path, dpi=300)
    plt.close(fig)
    print(f"Saved samples to {file_path}")



@torch.no_grad()
def test(model: nn.Module, testloader: DataLoader, diffusor, device, args, dataset_type: str = "val"):
    # Task (2.2): implement testing functionality, including generation of stored images.
    # Task: Implement - adapt code and method signature as needed
    model.eval()

    samples_processed = 0
    timesteps = diffusor.timesteps

    test_loss = 0

    pbar = tqdm(testloader)
    for step, (images, labels) in enumerate(pbar):
        images = images.to(device)
        labels = labels.to(device) if args.cfg else None  # ex2.4: class labels only for classifier-free guidance
        t = torch.randint(0, timesteps, (len(images), ), device=device).long()
        loss = diffusor.p_losses(model, images, t, loss_type="l2", y=labels)  # eval mode => conditional loss
        test_loss += loss.item() * len(images)  # weigh each loss by its batch length
        samples_processed += len(images)

        if args.dry_run:
            break

    test_loss /= samples_processed

    print(f"Loss on {dataset_type} dataset: {test_loss:.4f}")
    return test_loss


def train(model: nn.Module, trainloader, optimizer, diffusor, epoch, device, args):
    """Trains the model for one epoch and returns the mean training loss of this epoch."""
    model.train()
    batch_size = args.batch_size
    timesteps = args.timesteps
    total_loss, n_batches = 0.0, 0

    pbar = tqdm(trainloader)
    for step, (images, labels) in enumerate(pbar):

        images = images.to(device)
        labels = labels.to(device) if args.cfg else None  # ex2.4: class labels only for classifier-free guidance
        optimizer.zero_grad()

        # Algorithm 1 line 3: sample t uniformly for every example in the batch
        t = torch.randint(0, timesteps, (len(images),), device=device).long()  # len(images) = batch size
        loss = diffusor.p_losses(model, images, t, loss_type="l2", y=labels)  # model drops labels with prob. p_uncond

        loss.backward()
        optimizer.step()
        total_loss += loss.detach()  # stays on the GPU, avoids a synchronization in every step
        n_batches += 1

        if step % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, step * len(images), len(trainloader.dataset),
                100. * step / len(trainloader), loss.item()))
        if args.dry_run:
            break

    return (total_loss / n_batches).item()


def run(args):
    timesteps = args.timesteps
    image_size = 32  # TODO (2.5): Adapt to new dataset
    channels = 3
    epochs = args.epochs
    batch_size = args.batch_size
    device = "cuda" if not args.no_cuda and torch.cuda.is_available() else "cpu"

    num_classes = 10  # CIFAR10
    model = Unet(dim=image_size, channels=channels, dim_mults=(1, 2, 4,),
                 class_free_guidance=args.cfg, p_uncond=args.p_uncond, num_classes=num_classes).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr)

    noise_schedule = get_noise_schedule(args.schedule, timesteps, args.s_limit)
    diffusor = Diffusion(timesteps, noise_schedule, image_size, device)
    print(f"Beta schedule: {args.schedule}, T = {timesteps}, alpha_bar_T = {diffusor.sqrt_alphas_bar[-1].item() ** 2:.2e}")

    # define image transformations (e.g. using torchvision)
    transform = Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),    # turn into torch Tensor of shape CHW, divide by 255
        # scale data to [-1, 1] to aid diffusion process: (t - 0.5) / 0.5 = 2t - 1
        # (no lambda here: DataLoader workers on Windows need a picklable transform)
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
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
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    valloader = DataLoader(valset, batch_size=batch_size, shuffle=False)

    # Download and load the test data
    testset = datasets.CIFAR10(dataset_path, download=True, train=False, transform=transform)
    testloader = DataLoader(testset, batch_size=int(batch_size/2), shuffle=True)

    save_path = Path(f"gen/{args.run_name}")
    save_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(f"checkpoints/{args.run_name}")
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    if args.load_ckpt is not None:
        load_checkpoint(model, args.load_ckpt, args, device)  # note: the optimizer state is not restored

    if not args.sample_only:
        # store the run configuration next to the checkpoint, checked again when the checkpoint is loaded
        (checkpoint_path / "args.json").write_text(json.dumps(vars(args), indent=2))
        loss_log = checkpoint_path / "losses.csv"
        with open(loss_log, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss"])

        for epoch in range(epochs):
            train_loss = train(model, trainloader, optimizer, diffusor, epoch, device, args)
            val_loss = test(model, valloader, diffusor, device, args, "val")
            with open(loss_log, "a", newline="") as f:  # written after every epoch, so it survives a crash
                csv.writer(f).writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}"])
            if args.save_model:  # save after every epoch, so the trained model is not lost if the run fails later
                torch.save(model.state_dict(), checkpoint_path / "ckpt.pt")

        test_loss = test(model, testloader, diffusor, device, args, "test")
        (checkpoint_path / "results.json").write_text(json.dumps({"test_loss": test_loss}, indent=2))

    n_images = 8
    class_names = dataset.classes if args.cfg else None  # ex2.4: one column per class, one row per guidance weight
    sample_and_save_images(n_images, diffusor, model, device, save_path, reverse_transform, class_names, args.w)


if __name__ == '__main__':
    args = parse_args()
    # TODO (2.2): Add visualization capabilities
    run(args)
