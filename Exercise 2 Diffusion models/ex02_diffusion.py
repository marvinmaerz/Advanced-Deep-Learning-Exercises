import torch
import torch.nn.functional as F
from torch import Tensor
from ex02_helpers import extract
from tqdm import tqdm


def linear_beta_schedule(beta_start, beta_end, timesteps):
    """
    standard linear beta/variance schedule as proposed in the original paper
    """
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule as proposed in https://arxiv.org/abs/2102.09672
    Args:
        timesteps: Number of diffusion steps T
        s: Small offset preventing beta_t from being too small near t = 0
    Returns:
        Betas, shape [timesteps]
    """
    # Task (2.3): Implement cosine beta/variance schedule as discussed in the paper mentioned above
    t = torch.arange(timesteps + 1, dtype=torch.float64)
    f_t = cosine_schedule_f(t, timesteps, s)
    alphas_bar = f_t / f_t[0]
    betas = 1 - alphas_bar[1:] / alphas_bar[:-1]
    betas = torch.clamp(betas, max=0.999)  # per the paper
    return betas.float()


def cosine_schedule_f(t: Tensor, T: int, s: float = 0.008) -> Tensor:
    """
    f(t) of Eq. 17 of https://arxiv.org/abs/2102.09672
    Args:
        t: Timesteps, shape [T+1]
        T: Total number of timesteps
        s: Small offset preventing beta_t from being too small near t = 0
    Returns:
        f(t), shape [T+1]
    """
    return torch.cos(((t / T + s) / (1 + s)) * torch.pi / 2) ** 2



def sigmoid_beta_schedule(beta_start, beta_end, timesteps, s_limit=6.0):
    """
    sigmoidal beta schedule - following a sigmoid function.
    Eq. 10 of the exercise sheet
    Args:
        beta_start: Lower bound for beta, approached at the start of the diffusion
        beta_end: Upper bound for beta, approached at the end of the diffusion
        timesteps: Number of diffusion steps T
        s_limit: Controlling shape of sigmoid function
    Returns:
        Betas, shape [timesteps]
    """
    # Task (2.3): Implement a sigmoidal beta schedule. Note: identify suitable limits of where you want to sample the sigmoid function.
    # Note that it saturates fairly fast for values -x << 0 << +x
    t = torch.arange(1, timesteps + 1, dtype=torch.float32)
    sigmoid_input = -s_limit + 2 * t / timesteps * s_limit
    return beta_start + torch.sigmoid(sigmoid_input) * (beta_end - beta_start)


class Diffusion:

    # Task (2.4): Adapt all methods in this class for the conditional case. You can use y=None to encode that you want to train the model fully unconditionally.
    # Only the methods calling the model need class labels; the forward process (q_sample) and the schedule are class-independent.

    def __init__(self, timesteps: int, get_noise_schedule, img_size: int, device="cuda"):
        """
        Takes the number of noising steps, a function for generating a noise schedule as well as the image size as input.

        Args:
            timesteps: Number of denoising steps
            get_noise_schedule: Function that generates noise schedule
            img_size: Image size for input
        """
        self.timesteps = timesteps

        self.img_size = img_size
        self.device = device

        # Compute the central values for the equation in the forward pass to quickly use them in the forward pass
        # define beta schedule
        self.betas = get_noise_schedule(self.timesteps)  # shape [timesteps] => one beta for one timestep

        # define alphas (same shape as betas)
        alphas = 1 - self.betas
        alphas_bar = torch.cumprod(alphas, dim=0)
        alphas_bar_prev = F.pad(alphas_bar[:-1], (1, 0), value=1.0)  # alpha_bar_{t-1}, with alpha_bar_0 = 1 (no noise)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_bar = torch.sqrt(alphas_bar)
        self.sqrt_one_minus_alphas_bar = torch.sqrt(1 - alphas_bar)

        # calculations for posterior q(x_{t-1} | x_t, x_0), Eq. 7 of the DDPM paper: mean = coef_x0 * x_0 + coef_xt * x_t
        self.posterior_coef_x0 = self.betas * torch.sqrt(alphas_bar_prev) / (1 - alphas_bar)
        self.posterior_coef_xt = (1 - alphas_bar_prev) * torch.sqrt(alphas) / (1 - alphas_bar)
        self.betas_sqrt = torch.sqrt(self.betas)

    @torch.no_grad()
    def p_sample(self, model, x: Tensor, t: Tensor, t_index: int, y: Tensor = None, w: float = 0.0) -> Tensor:
        """
        Algorithm 2 (Sampling), Line 4 (inside for loop body), or Equation 11 in the paper.
        Performs one reverse / denoising step.
        Computes x_t-1.
        Args:
            model: Noise prediction model used to subtract noise from noisy image
            x: Images at timestep t, shape [B,C,H,W]
            t: Timestep vector, shape [B]
            t_index: Index to decide what z should be
            y: ex2.4: Class labels, shape [B], or None for unconditional sampling
            w: ex2.4: Guidance weight of classifier-free guidance, only used if y is given (w = 0: purely conditional)
        Returns:
            Images at timestep t-1, i.e. x_{t-1}
        """
        # Task (2.2): implement the reverse diffusion process of the model for (noisy) samples x and timesteps t. Note that x and t both have a batch dimension
        # Task (2.2): The method should return the image at timestep t-1.
        x_shape = x.shape

        # get variables needed in formula
        z = torch.randn_like(x) if t_index > 0 else torch.zeros_like(x)  # additional noise vector
        if y is None:
            noise_pred = model(x, t)  # unconditional
        else:
            noise_pred = model(x, t, y)  # conditional prediction eps(x_t, c)
            if w != 0:
                # Task (2.4): classifier-free guidance, Eq. 11 of the exercise sheet
                noise_pred_uncond = model(x, t, None)  # unconditional prediction eps(x_t) via the null token
                noise_pred = (1 + w) * noise_pred - w * noise_pred_uncond
        sqrt_alpha_bar = extract(self.sqrt_alphas_bar, t, x_shape)
        sqrt_one_minus_alpha_bar = extract(self.sqrt_one_minus_alphas_bar, t, x_shape)
        coef_x0 = extract(self.posterior_coef_x0, t, x_shape)
        coef_xt = extract(self.posterior_coef_xt, t, x_shape)
        beta_sqrt = extract(self.betas_sqrt, t, x_shape)

        # calculate x_t-1: estimate x_0 from the noise prediction (invert q_sample) and clip it to the data range [-1, 1].
        # Without the clipping, these steps are algebraically identical to Eq. 8. But for beta_t close to 1
        # (cosine: beta_T = 0.999), Eq. 8 amplifies the error of noise_pred ~30x and sampling diverges.
        x_zero_pred = ((x - sqrt_one_minus_alpha_bar * noise_pred) / sqrt_alpha_bar).clamp(-1, 1)
        posterior_mean = coef_x0 * x_zero_pred + coef_xt * x
        x_denoised = posterior_mean + beta_sqrt * z

        return x_denoised

    # Algorithm 2 (including returning all images)
    @torch.no_grad()
    def sample(self, model, image_size: int, batch_size: int=16, channels: int=3, y: Tensor = None, w: float = 0.0) -> Tensor:
        """
        Algorithm 2 (Sampling) of the paper.
        Full sampling path from random noise to images.
        Args:
            model: Denoising prediction model
            image_size: Describes rectangular [H,W] image size with H=W=image_size
            batch_size: B, ignored if y is given (then B = len(y))
            channels: C
            y: ex2.4: Class label for each image to generate, shape [B], or None for unconditional sampling
            w: ex2.4: Guidance weight of classifier-free guidance, only used if y is given
        Returns:
            Generated images, shape [B,C,H,W]
        """
        # Task (2.2): Implement the full reverse diffusion loop from random noise to an image, iteratively ''reducing'' the noise in the generated image.
        # Task (2.2): Return the generated images
        if y is not None:
            y = y.to(self.device)
            batch_size = len(y)
        shape = (batch_size, channels, image_size, image_size)
        x = torch.randn(shape, device=self.device)
        for t in tqdm(range(self.timesteps - 1, -1, -1), desc="Sampling"):  # timesteps-1 ... 0
            t_batched = torch.tensor(t, device=self.device).repeat(batch_size)  # shape [B], same t instead of random ones for each entry
            x = self.p_sample(model, x, t_batched, t, y, w)
        return x

    def q_sample(self, x_zero: Tensor, t: Tensor, noise=None) -> Tensor:
        """
        Forward diffusion from x_0 to x_t, i.e. sampling from the q distribution (using the nice property).
        Args:
            x_zero: Image at timestep 0, shape [B, C, H, W]
            t: Number of timesteps to add noise for each image in the batch, shape [B]
            noise: Noise to use for diffusion
        Returns:
            Noised images x_t at timestep t, shape [B, C, H,W]
        """
        # Task (2.2): Implement the forward diffusion process using the beta-schedule defined in the constructor; if noise is None, you will need to create a new noise vector, otherwise use the provided one.
        if noise is None:
            noise = torch.randn_like(x_zero)
        sqrt_alpha_bar = extract(self.sqrt_alphas_bar, t, x_zero.shape)
        sqrt_one_minus_alpha_bar = extract(self.sqrt_one_minus_alphas_bar, t, x_zero.shape)
        x_t = sqrt_alpha_bar * x_zero + sqrt_one_minus_alpha_bar * noise
        return x_t

    def p_losses(self, denoise_model, x_zero: Tensor, t: Tensor, noise=None, loss_type="l1", y: Tensor = None) -> Tensor:
        """
        Algorithm 1 (Training) of the paper.
        Computes the loss on predicted noise using the denoise_model.
        Args:
            denoise_model: Model that predicts noise from given image
            x_zero: Image containing no noise, shape [B,C,H,W]
            t: Number of timesteps to add noise for each image in the batch, shape [B]
            noise: Noise to add for diffusion
            loss_type: Allowed: "l1" or "l2"
            y: ex2.4: Class labels, shape [B], or None to train fully unconditionally
        Returns:
            Scalar loss tensor
        """
        # Task (2.2): compute the input to the network using the forward diffusion process and predict the noise using the model; if noise is None, you will need to create a new noise vector, otherwise use the provided one.
        if noise is None:
            noise = torch.randn_like(x_zero)

        x_t = self.q_sample(x_zero, t, noise)
        # with labels, the model itself replaces them by the null token with probability p_uncond (in training mode)
        noise_pred = denoise_model(x_t, t) if y is None else denoise_model(x_t, t, y)

        if loss_type == 'l1':
            # Task (2.2): implement an L1 loss for this task
            loss = F.l1_loss(noise_pred, noise)
        elif loss_type == 'l2':
            # Task (2.2): implement an L2 loss for this task
            loss = F.mse_loss(noise_pred, noise)
        else:
            raise NotImplementedError(f"Unknown loss type: {loss_type}")

        return loss
