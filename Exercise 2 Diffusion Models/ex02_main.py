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
from ex02_diffusion import Diffusion, cosine_beta_schedule, linear_beta_schedule, sigmoid_beta_schedule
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
    parser.add_argument('--results_dir', type=str, default="results", help='folder the results/<run_name> output is saved in (default: results)')
    parser.add_argument('--dry_run', action='store_true', default=False, help='quickly check a single pass')
    parser.add_argument('--schedule', type=str, default='linear', choices=['linear', 'cosine', 'sigmoid'])                                  # add scheduler type argument
    parser.add_argument('--eval_only', action='store_true', default=False, help='skip training and evaluate saved checkpoint on test set')  # add eval_only argument
    parser.add_argument('--ckpt_path', type=str, default=None, help='optional explicit path to .pt checkpoint for evaluation')              # add path to checkpoint
    parser.add_argument('--cfg', action='store_true', default=False, help='enable classifier-free guidance')                                # add classifier-free guidance argument
    parser.add_argument('--p_uncond', type=float, default=0.1, help='probability of dropping class label during training (default: 0.1)')   # add probability of dropping class labels
    parser.add_argument('--guidance_scales', type=float, nargs='+', default=[0.0, 1.0, 2.0, 4.0], help='guidance weights w to sample with when --cfg is enabled') # add guidance scales argument
    return parser.parse_args()


@torch.no_grad()
def evaluate_and_save_test_results(model, testloader, diffusor, device, args, ckpt_used, store_path):
    model.eval()
    os.makedirs(store_path, exist_ok=True)
    timesteps = args.timesteps

    eval_timesteps = [0, timesteps // 4, timesteps // 2, (3 * timesteps) // 4, timesteps - 1]
    timestep_losses = {t_val: 0.0 for t_val in eval_timesteps}
    num_batches = 0

    for images, labels in testloader:
        images = images.to(device)
        y = labels.to(device) if args.cfg else None  # use labels if classifier-free guidance enabled
        for t_val in eval_timesteps:
            t = torch.full((len(images),), t_val, device=device, dtype=torch.long)
            loss = diffusor.p_losses(model, images, t, loss_type="l2", y=y)
            timestep_losses[t_val] += loss.item()
        num_batches += 1
        if args.dry_run:
            break

    avg_losses = {t_val: total / max(num_batches, 1) for t_val, total in timestep_losses.items()}
    mean_loss = sum(avg_losses.values()) / len(avg_losses)

    lines = [
        f"run_name: {args.run_name}",
        f"schedule: {args.schedule}",
        f"timesteps: {args.timesteps}",
        f"batch_size: {args.batch_size}",
        f"lr: {args.lr}",
        f"checkpoint: {ckpt_used}",
        f"test_mean_l2_loss: {mean_loss:.6f}",
        "per_timestep_l2_loss:",
    ]
    for t_val, l in avg_losses.items():
        lines.append(f"  t={t_val}: {l:.6f}")

    report_text = "\n".join(lines) + "\n"
    out_file = os.path.join(store_path, "test_results.txt")
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(report_text)
    print(f"Saved test evaluation to: {out_file}")
    return mean_loss

@torch.no_grad()
def sample_and_save_images(n_images, diffusor, model, device, store_path, reverse_transform, y=None, guidance_scale=0.0, n_row=4, suffix=""):
    # TODO: Implement - adapt code and method signature as needed
    model.eval()                                    # eval mode for inference
    os.makedirs(store_path, exist_ok=True)          # make sure target directory exists

    # run full reverse diffusion process; sample() returns list of images from T-1 to 0
    imgs = diffusor.sample(model, image_size=diffusor.img_size, batch_size=n_images, channels=3, y=y, guidance_scale=guidance_scale)
    final_imgs = imgs[-1]                           # final denoised images at t = 0
    final_imgs = (final_imgs.clamp(-1, 1) + 1) / 2  # scale from model numeric range [-1, 1] to [0, 1] for saving

    # save final images at t=0
    save_image(final_imgs, os.path.join(store_path, f"samples{suffix}.png"), nrow=n_row)     # final_imgs shape (n_images, 3, 32, 32) arranges n_images into grdi with 4 images per row

    # save timestep progression grid for first sample (index 0) across 10 evenly spaced timesteps
    step_indices = np.linspace(0, len(imgs) - 1, num=10, dtype=int)
    progression_imgs = torch.stack([imgs[idx][0] for idx in step_indices])  # shape: (10, 3, H, W)
    progression_imgs = (progression_imgs.clamp(-1, 1) + 1) / 2              # convert tp range [0, 1]
    save_image(progression_imgs, os.path.join(store_path, f"progression{suffix}.png"), nrow=10)

    # GIF visualization: use reverse_transform (requires CPU) to build PIL frames for sample 0
    frames = [reverse_transform(step_img[0].cpu()) for step_img in imgs]
    frames[0].save(
        os.path.join(store_path, f"generation{suffix}.gif"),
        save_all=True,
        append_images=frames[1:],
        duration=50,  # 50 ms per frame
        loop=0        # loop forever
    )

@torch.no_grad()
def test(model, testloader, diffusor, device, args):
    # TODO: Implement - adapt code and method signature as needed
    model.eval()
    timesteps = args.timesteps

    # eval fixed, evenly spaced timesteps
    eval_timesteps = [0, timesteps // 4, timesteps // 2, (3 * timesteps) // 4, timesteps - 1]    # pick timesteps at 0, 25%, 50%, 75%, 100% of total timesteps
    timestep_losses = {t_val: 0.0 for t_val in eval_timesteps}
    num_batches = 0

    for images, labels in testloader:
        images = images.to(device)                                                      # move to device (GPU)
        for t_val in eval_timesteps:           
            t = torch.full((len(images),), t_val, device=device, dtype=torch.long)      # create batch-sized tensor filled with the fixed timestep t_val
            y = labels.to(device) if args.cfg else None                                 # use labels if classifier-free guidance enabled
            loss = diffusor.p_losses(model, images, t, loss_type="l2", y=y)             # compute loss for this batch at timestep t_val
            timestep_losses[t_val] += loss.item()                                       # accumulate loss for this timestep
        num_batches += 1

        if args.dry_run:
            break

    # average losses per-timestep and mean loss across all batches
    avg_losses = {t_val: total / num_batches for t_val, total in timestep_losses.items()}
    mean_loss = sum(avg_losses.values()) / len(avg_losses)

    # print eval results
    print(f"Eval Mean Loss: {mean_loss:.6f}")
    for t_val, l in avg_losses.items():
        print(f"  t={t_val}: {l:.4f}")

    return mean_loss


def train(model, trainloader, optimizer, diffusor, epoch, device, args):
    model.train()  # ensure model is back in training mode after test()
    batch_size = args.batch_size
    timesteps = args.timesteps

    pbar = tqdm(trainloader)
    for step, (images, labels) in enumerate(pbar):

        images = images.to(device)
        y = labels.to(device) if args.cfg else None  # use labels only if classifier-free guidance is enabled
        optimizer.zero_grad()

        # Algorithm 1 line 3: sample t uniformly for every example in the batch
        t = torch.randint(0, timesteps, (len(images),), device=device).long()
        loss = diffusor.p_losses(model, images, t, loss_type="l2", y=y)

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

    num_classes = 10 if args.cfg else None  # CIFAR-10 has 10 classes
    model = Unet(dim=image_size, channels=channels, dim_mults=(1, 2, 4,), class_free_guidance=args.cfg, p_uncond=args.p_uncond, num_classes=num_classes).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr)

    # conditional beta schedule selection based on command-line argument
    # The beta range [0.0001, 0.02] of Ho et al. is meant for T = 1000. Scale it by 1000/T (as in the code of
    # Nichol & Dhariwal), so the total noise sum(beta) and thus alpha_bar_T ~ 0 (pure noise at t = T, where sampling
    # starts) do not depend on the number of timesteps. The cosine schedule is defined via t/T and needs no scaling.
    scale = 1000 / timesteps
    beta_start, beta_end = scale * 0.0001, scale * 0.02
    if args.schedule in ("linear", "sigmoid") and beta_end >= 1:
        raise ValueError(f"Too few timesteps ({timesteps}) for the {args.schedule} schedule: scaled beta_end = {beta_end:.3f} >= 1")
    if args.schedule == "linear":
        my_scheduler = lambda x: linear_beta_schedule(beta_start, beta_end, x)
    elif args.schedule == "cosine":
        my_scheduler = lambda x: cosine_beta_schedule(x)
    elif args.schedule == "sigmoid":
        my_scheduler = lambda x: sigmoid_beta_schedule(beta_start, beta_end, x)
    else:
        raise ValueError(f"Unknown schedule type: {args.schedule}")
    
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

    # set up data loaders for training, validation, and testing
    pin_memory = device == "cuda"               # use pinned memory for faster host-to-device transfer
    gen = torch.Generator().manual_seed(42)     # set seed for reproducibility of splits

    dataset = datasets.CIFAR10('/proj/aimi-adl/CIFAR10/', download=True, train=True, transform=transform)
    trainset, valset = torch.utils.data.random_split(dataset, [int(len(dataset) * 0.9), len(dataset) - int(len(dataset) * 0.9)], generator=gen)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, pin_memory=pin_memory)
    valloader = DataLoader(valset, batch_size=batch_size, shuffle=False, pin_memory=pin_memory)

    # Download and load the test data
    testset = datasets.CIFAR10('/proj/aimi-adl/CIFAR10/', download=True, train=False, transform=transform)
    testloader = DataLoader(testset, batch_size=int(batch_size/2), shuffle=True, pin_memory=pin_memory)


    save_path = os.path.join(args.results_dir, args.run_name)  # TODO: Adapt to your needs
    ckpt_dir = os.path.join("models", args.run_name)
    best_ckpt_path = os.path.join(ckpt_dir, "best.pt")
    final_ckpt_path = os.path.join(ckpt_dir, "ckpt.pt")

    # If eval_only is set, skip training and evaluate the model on test set using saved checkpoint
    if not args.eval_only:
        best_val_loss = float("inf")
        for epoch in range(epochs):
            train(model, trainloader, optimizer, diffusor, epoch, device, args)
            val_loss = test(model, valloader, diffusor, device, args)
            if args.save_model and val_loss < best_val_loss:
                best_val_loss = val_loss
                os.makedirs(ckpt_dir, exist_ok=True)
                torch.save(model.state_dict(), best_ckpt_path)

        if args.save_model:
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save(model.state_dict(), final_ckpt_path)

    # load checkpoint for test eval
    if args.ckpt_path is not None:
        ckpt_to_load = args.ckpt_path
    elif os.path.exists(best_ckpt_path):
        ckpt_to_load = best_ckpt_path
    else:
        ckpt_to_load = final_ckpt_path

    ckpt_label = "none (untrained/in-memory)"
    if os.path.exists(ckpt_to_load):
        state_dict = torch.load(ckpt_to_load, map_location=device)
        model.load_state_dict(state_dict)
        ckpt_label = ckpt_to_load

    if args.cfg:
        # 4 rows x 10 columns: each column corresponds to one CIFAR-10 class (0..9)
        # 0:airplane, 1:automobile, 2:bird, 3:cat, 4:deer, 5:dog, 6:frog, 7:horse, 8:ship, 9:truck
        samples_per_class = 4
        # Create 40 labels: [0..9, 0..9, 0..9, 0..9]
        class_labels = torch.arange(10, device=device).repeat(samples_per_class)
        # Generate and save grid for each guidance weight w
        for w in args.guidance_scales:
            print(f"Sampling with CFG guidance scale w={w}...")
            sample_and_save_images(
                len(class_labels), diffusor, model, device, save_path, reverse_transform,
                y=class_labels, guidance_scale=w, n_row=10, suffix=f"_w{w}"
            )
    else:
        # Unconditional fallback: generate 8 random images in a 2x4 grid
        n_images = 8
        sample_and_save_images(n_images, diffusor, model, device, save_path, reverse_transform)

    evaluate_and_save_test_results(model, testloader, diffusor, device, args, ckpt_label, save_path)


if __name__ == '__main__':
    args = parse_args()
    # TODO (2.2): Add visualization capabilities
    run(args)
