import torch
import torch.nn.functional as F
from ex02_helpers import extract
from tqdm import tqdm


def linear_beta_schedule(beta_start, beta_end, timesteps):
    """
    standard linear beta/variance schedule as proposed in the original paper
    """
    return torch.linspace(beta_start, beta_end, timesteps)


# TODO: Transform into task for students
def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule as proposed in https://arxiv.org/abs/2102.09672
    """
    # TODO (2.3): Implement cosine beta/variance schedule as discussed in the paper mentioned above
    pass


def sigmoid_beta_schedule(beta_start, beta_end, timesteps):
    """
    sigmoidal beta schedule - following a sigmoid function
    """
    # TODO (2.3): Implement a sigmoidal beta schedule. Note: identify suitable limits of where you want to sample the sigmoid function.
    # Note that it saturates fairly fast for values -x << 0 << +x
    pass


class Diffusion:

    # TODO (2.4): Adapt all methods in this class for the conditional case. You can use y=None to encode that you want to train the model fully unconditionally.

    def __init__(self, timesteps, get_noise_schedule, img_size, device="cuda"):
        """
        Takes the number of noising steps, a function for generating a noise schedule as well as the image size as input.
        """
        self.timesteps = timesteps

        self.img_size = img_size
        self.device = device

        # define beta schedule
        self.betas = get_noise_schedule(self.timesteps)

        # TODO (2.2): Compute the central values for the equation in the forward pass already here so you can quickly use them in the forward pass.
        # Note that the function torch.cumprod may be of help

        # define alphas
        # NOTE: kept on CPU, since helpers.extract() gathers with t.cpu() and moves the result to t.device
        self.alphas = 1. - self.betas                                         # alpha_t
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)               # alpha_bar_t

        # calculations for diffusion q(x_t | x_{t-1}) and others  (Eq. 4)
        # x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)

        # calculations for the reverse step  (Eq. 8)
        # x_{t-1} = 1/sqrt(alpha_t) * (x_t - beta_t / sqrt(1 - alpha_bar_t) * eps_theta) + sqrt(beta_t) * z
        self.sqrt_recip_alphas = torch.sqrt(1. / self.alphas)                 # 1 / sqrt(alpha_t)
        self.eps_coef = self.betas / self.sqrt_one_minus_alphas_cumprod      # beta_t / sqrt(1 - alpha_bar_t)
        self.sqrt_betas = torch.sqrt(self.betas)                              # sigma_t = sqrt(beta_t)  (sigma_t^2 = beta_t, as on the sheet)

    @torch.no_grad()
    def p_sample(self, model, x, t, t_index):
        # TODO (2.2): implement the reverse diffusion process of the model for (noisy) samples x and timesteps t. Note that x and t both have a batch dimension
        z = torch.randn_like(x) if t_index > 0 else torch.zeros_like(x)
        noise = model(x, t)
        # per-sample coefficients of shape (B, 1, 1, 1) for the timesteps in t
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, x.shape)
        eps_coef_t = extract(self.eps_coef, t, x.shape)
        sqrt_betas_t = extract(self.sqrt_betas, t, x.shape)
        x_t_minus_one = sqrt_recip_alphas_t * (x - eps_coef_t * noise) + sqrt_betas_t * z
        # Equation 11 in the paper
        # Use our model (noise predictor) to predict the mean

        # TODO (2.2): The method should return the image at timestep t-1.
        return x_t_minus_one

    # Algorithm 2 (including returning all images)
    @torch.no_grad()
    def sample(self, model, image_size, batch_size=16, channels=3):
        # TODO (2.2): Implement the full reverse diffusion loop from random noise to an image, iteratively ''reducing'' the noise in the generated image.
        img = torch.randn(batch_size, channels, image_size, image_size, device=self.device)  # x_T ~ N(0, I)
        imgs = []
        for i in tqdm(reversed(range(self.timesteps)), total=self.timesteps, desc="sampling"):
            t = torch.full((batch_size,), i, device=self.device, dtype=torch.long)
            img = self.p_sample(model, img, t, i)
            imgs.append(img.cpu())

        # TODO (2.2): Return the generated images
        return imgs  # all intermediate images x_{T-1}, ..., x_0; imgs[-1] is the final x_0

    # forward diffusion (using the nice property)
    def q_sample(self, x_zero, t, noise=None):
        # TODO (2.2): Implement the forward diffusion process using the beta-schedule defined in the constructor; if noise is None, you will need to create a new noise vector, otherwise use the provided one.
        if noise is None:
            noise = torch.randn_like(x_zero)
        # Eq. 4: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_zero.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x_zero.shape)
        x_t = sqrt_alphas_cumprod_t * x_zero + sqrt_one_minus_alphas_cumprod_t * noise
        return x_t

    def p_losses(self, denoise_model, x_zero, t, noise=None, loss_type="l1"):
        # TODO (2.2): compute the input to the network using the forward diffusion process and predict the noise using the model; if noise is None, you will need to create a new noise vector, otherwise use the provided one.
        if noise is None:
            noise = torch.randn_like(x_zero)  # create the noise first, so the same noise is added and used as target
        x_t = self.q_sample(x_zero, t, noise)
        predicted_noise = denoise_model(x_t, t)

        if loss_type == 'l1':
            # TODO (2.2): implement an L1 loss for this task
            loss = F.l1_loss(predicted_noise, noise)
        elif loss_type == 'l2':
            # TODO (2.2): implement an L2 loss for this task
            loss = F.mse_loss(predicted_noise, noise)
        else:
            raise NotImplementedError()

        return loss
