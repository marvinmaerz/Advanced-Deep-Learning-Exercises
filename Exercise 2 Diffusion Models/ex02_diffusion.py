import torch
import torch.nn.functional as F
from ex02_helpers import extract
from tqdm import tqdm


def linear_beta_schedule(beta_start, beta_end, timesteps):
    """
    standard linear beta/variance schedule as proposed in the original paper
    """
    return torch.linspace(beta_start, beta_end, timesteps)


# note: beta controls how muich noise added and alpha is how much signal is kept; alpha = 1 - beta
def cosine_beta_schedule(timesteps, s=0.008):       # s small offset, to prevent beta_0 being too close to 0
    """
    cosine schedule as proposed in https://arxiv.org/abs/2102.09672
    Args:
        timesteps: Number of diffusion steps T
        s: Small offset preventing beta_t from being too small near t = 0
    Returns:
        Betas, shape [timesteps]
    """
    # Task (2.3): Implement cosine beta/variance schedule as discussed in the paper mentioned above
    # T + 1 boundary points from t = 0 to t = T
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)  # [0.0, 1.0, 2.0, ..., timesteps]

    # noise schduler from equation (17)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2   # f(t) in the paper
    
    # recover per-step betas via beta_t = 1 - (alpha_bar_t / alpha_bar_{t-1}) - under equation (17)
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]  # normalize so alpha_bar_0 = 1
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])

    return torch.clip(betas, 0.0001, 0.999)    # paper after euquation (17) - clip to prevent singularities near t = T where alpha_bar_t -> 0 


def sigmoid_beta_schedule(beta_start, beta_end, timesteps, s_limit=6.0):   # s_limit prevents fast saturation of sigmoid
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
    t = torch.arange(timesteps, dtype=torch.float32)        # rimesteps t = 0, 1, ..., T-1
    # exercise eq. (10): map t to [-s_limit, +s_limit) where sigmoid transitions smoothly without saturating early
    x = -s_limit + (2 * t / timesteps) * s_limit
    betas = beta_start + torch.sigmoid(x) * (beta_end - beta_start)

    return betas


class Diffusion:

    # Task (2.4): Adapt all methods in this class for the conditional case. You can use y=None to encode that you want to train the model fully unconditionally.

    def __init__(self, timesteps, get_noise_schedule, img_size, device="cuda"):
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

        # Task (2.2): Compute the central values for the equation in the forward pass already here so you can quickly use them in the forward pass.
        # define beta schedule
        self.betas = get_noise_schedule(self.timesteps) # shape [timesteps] => one beta for one timestep

        # define alphas and cumulative product (same shape as betas)
        self.alphas = 1.0 - self.betas                                              # controls how much noise is kept in each step, 1 - beta_t
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)                     # cumulative product: x_1 x x_2 ... x_t
        self.alphas_cumprod_prev= F.pad(self.alphas_cumprod[:-1], (1,0), value=1.0) # is alpha_t-1 with padding 1.0 at index alpha_0-1

        # calculations for diffusion q(x_t | x_{t-1}) and others
        # Calculations for forward diffusion x_t Eq. 2.2a)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_alphas_cumprod_minus_one = torch.sqrt(1.0 - self.alphas_cumprod)

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        # paper equation (8)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)                              # 1 / sqrt(alphat_t)
        self.posterior_mean_coef_noise = self.betas / self.sqrt_alphas_cumprod_minus_one    # beta_t / sqrt(1-alpha_t)
        self.sqrt_betas = torch.sqrt(self.betas)                                            # beta_t controls how much noise is added in each step, sqrt(beta_t) is the std of the noise added in each step

        # Added for cosine stability (clamped x_0 prediction -> posterior mean)
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )

    # one denoising step x_t -> x_t-1
    @torch.no_grad()
    def p_sample(self, model, x, t, t_index, y=None, guidance_scale=0.0):
        """
        Algorithm 2 (Sampling), Line 4 (inside for loop body), or Equation 11 in the paper.
        Performs one reverse / denoising step.
        Computes x_t-1.
        Args:
            model: Noise prediction model used to subtract noise from noisy image
            x: Images at timestep t, shape [B,C,H,W]
            t: Timestep vector, shape [B]
            t_index: Index to decide what noise (z in formula) should be
            y: ex2.4: Class labels, shape [B], or None for unconditional sampling
            guidance_scale: ex2.4: Guidance weight w of classifier-free guidance, only used if y is given (0: purely conditional)
        Returns:
            Images in same batch at timestep t-1, i.e. x_{t-1}
        """
        # Task (2.2): implement the reverse diffusion process of the model for (noisy) samples x and timesteps t. Note that x and t both have a batch dimension
        # Task (2.2): The method returns the image at timestep t-1 with random noise added

        # extract() indexes each 1D schedule tensor by timestep t (shape: (batch_size,))
        # and reshapes the values to (batch_size, 1, 1, 1) so they broadcast across C, H, W of x
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x.shape)       # for equation 7 Ho. et. al.
        sqrt_alphas_cumprod_minus_one_t = extract(                                  # for equation 7 Ho. et. al.
            self.sqrt_alphas_cumprod_minus_one, t, x.shape
        )
        # imporved denois. paper equation 11, (sqrt(cumprod_a_t-1)*beta_t/ (1-cumprod_a_t)) * x_0 -> weight given the prdicted clean image
        coef1 = extract(self.posterior_mean_coef1, t, x.shape)
        # (sqrt(a_t)* (1-a_t-1)/(1-cumprod_a_t)) * x_t  -> weight given to keep current noise
        coef2 = extract(self.posterior_mean_coef2, t, x.shape)

        # 2.4 classifier free guidance
        if y is not None and guidance_scale > 0.0:  # do classifier free guidance
            eps_cond = model(x, t, y)          # conditional prediction
            eps_uncond = model(x, t)           # unconditional prediction
            predicted_noise = (1.0 + guidance_scale) * eps_cond - guidance_scale * eps_uncond # combination, exercise eq. (11)
        else:  # uncoditional prediction
            # model(x, t) predicts the noise epsilon_theta(x_t, t) present in the noisy image x
            predicted_noise = model(x, t, classes=y)    # predict total cumulative noise added from t=0 to t

        # reconstruct of image at x_0 and clamp to [-1, 1] to prevent blow-up when beta_t -> 0.999
        # image - noise weight () * / singal weight (how much of original image is kept at t)
        x_start = (x - sqrt_alphas_cumprod_minus_one_t * predicted_noise) / sqrt_alphas_cumprod_t
        x_start = x_start.clamp(-1.0, 1.0)
        # Equation 7 / 11 in the paper: estimate the posterior mean of p_theta(x_{t-1} | x_t, x_0)
        model_mean = coef1 * x_start + coef2 * x        # weighted average of x_start and x (best deterministic guess for x_{t-1})

        # at t_index = 0 / final step, no additional noise is added
        if t_index == 0:
            return model_mean

        # For t > 0, add scaled Gaussian noise z ~ N(0, I) with std sqrt(posterior_variance_t)
        posterior_std_t = torch.sqrt(extract(self.posterior_variance, t, x.shape))
        noise = torch.randn_like(x)    # randn_like matches shape of x
        x_denoised = model_mean + posterior_std_t * noise

        return x_denoised

    # Algorithm 2 (including returning all images)
    @torch.no_grad()
    def sample(self, model, image_size, batch_size=16, channels=3, y=None, guidance_scale=0.0):
        """
        Algorithm 2 (Sampling) of the paper.
        Full sampling path from random noise to images.
        Args:
            model: Denoising prediction model
            image_size: Describes rectangular [H,W] image size with H=W=image_size
            batch_size: B, ignored if y is given (then B = len(y))
            channels: C
            y: ex2.4: Class label for each image to generate, shape [B], or None for unconditional sampling
            guidance_scale: ex2.4: Guidance weight w of classifier-free guidance, only used if y is given
        Returns:
            Python list of generated images over timesteps, each list item has shape [B,C,H,W]. The last entry is the final image x_0.
        """
        # Task (2.2): Implement the full reverse diffusion loop from random noise to an image, iteratively ''reducing'' the noise in the generated image.
        # Task (2.2): Return the generated images
        if y is not None:
            y = y.to(self.device).long()    # long tensor because embedding requires 64bit
            batch_size = y.shape[0]         # batch size is determined by the number of labels provided
        # start from random noise
        img = torch.randn(
            (batch_size, channels, image_size, image_size),     # fill this tupel shape with random numbers
            device=self.device
        )
        imgs = []
        for i in tqdm(  # iteratively denoise backwards from timestep T-1 down to 0, displaying a tqdm progress bar
            reversed(range(0, self.timesteps)),
            desc="sampling loop time step",
            total=self.timesteps,
            leave=False,
        ):
            t = torch.full((batch_size,), i, device=self.device, dtype=torch.long)    # create a (batch_size,) tensor filled with the current timestep index i
            img = self.p_sample(model, img, t, i, y=y, guidance_scale=guidance_scale) # perform one reverse diffusion step (x_t -> x_{t-1}),  2.4 add CFG y & guidance
            imgs.append(img)
        return imgs

    # forward diffusion (using the nice property - closed-formulation)
    def q_sample(self, x_zero, t, noise=None):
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
            noise = torch.randn_like(x_zero)  # create new noise vector if none is provided
        # implements formula (4) from exercise sheet 
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_zero.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod_minus_one, t, x_zero.shape)
        # forward diffusion keeps total variance 1 with standard deviation of sqrt(1-alpha_bar_t)
        x_t = sqrt_alphas_cumprod_t * x_zero + sqrt_one_minus_alphas_cumprod_t * noise   # sqrt(alpha_t) * x_0 + sqrt(1-alpha_t) * epsilon (noise)
        return x_t

    def p_losses(self, denoise_model, x_zero, t, noise=None, loss_type="l1", y=None):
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
            noise = torch.randn_like(x_zero)  # create new noise vector if none is provided

        # create noisy input sample x_t using forward diffusion process q(x_t | x_0)
        x_t = self.q_sample(x_zero=x_zero, t=t, noise=noise)
        # predict added noise epsilon_theta(x_t, t) using denoising model
        predicted_noise = denoise_model(x_t, t, classes=y)         # predict noise added from t=0 to t

        if loss_type == 'l1':
            # Task (2.2): implement an L1 loss for this task
            loss = F.l1_loss(noise, predicted_noise)
        elif loss_type == 'l2':
            # Task (2.2): implement an L2 loss for this task
            loss = F.mse_loss(noise, predicted_noise)
        else:
            raise NotImplementedError()

        return loss
