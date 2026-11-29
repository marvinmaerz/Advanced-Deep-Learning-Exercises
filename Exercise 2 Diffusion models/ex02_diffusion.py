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

        Args:
            timesteps (int): Number of denoising steps
            get_noise_schedule: Function that generates noise schedule
            img_size: Image size for input
        """
        self.timesteps = timesteps

        self.img_size = img_size
        self.device = device

        # Compute the central values for the equation in the forward pass to quickly use them in the forward pass
        # define beta schedule
        self.betas = get_noise_schedule(self.timesteps)  # shape [timesteps]

        # define alphas (same shape as betas)
        alphas = 1 - self.betas
        alphas_bar = torch.cumprod(alphas, dim=0)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_bar = torch.sqrt(alphas_bar)
        self.sqrt_one_minus_alphas_bar = torch.sqrt(1 - alphas_bar)
        self.rec_sqrt_alphas = 1 / torch.sqrt(alphas)
        self.rec_sqrt_one_minus_alphas_bar = 1 / self.sqrt_one_minus_alphas_bar

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        self.betas_sqrt = torch.sqrt(self.betas)

    @torch.no_grad()
    def p_sample(self, model, x, t, t_index):
        """
        Algorithm 2 (Sampling), Line 4 (inside for loop body).
        Args:
            x: Image at timestep t
        Returns:
            Image at timestep t-1, i.e. x_{t-1}
        """
        # TODO (2.2): implement the reverse diffusion process of the model for (noisy) samples x and timesteps t. Note that x and t both have a batch dimension

        # Equation 11 in the paper
        # Use our model (noise predictor) to predict the mean

        # TODO (2.2): The method should return the image at timestep t-1.
        return x

    # Algorithm 2 (including returning all images)
    @torch.no_grad()
    def sample(self, model, image_size, batch_size=16, channels=3):
        """
        Algorithm 2 (Sampling) of the paper.
        """
        # TODO (2.2): Implement the full reverse diffusion loop from random noise to an image, iteratively ''reducing'' the noise in the generated image.

        # TODO (2.2): Return the generated images
        pass

    def q_sample(self, x_zero: torch.Tensor, t, noise=None):
        """
        Forward diffusion (using the nice property).
        Args:
            x_zero: Image at timestep 0, shape [B, C, H, W]
            t: Number of timesteps to add noise for each image in the batch, shape [B]
            noise: Noise to use for diffusion
        Returns:
            Noised image x_t at timestep t
        """
        # TODO (2.2): Implement the forward diffusion process using the beta-schedule defined in the constructor; if noise is None, you will need to create a new noise vector, otherwise use the provided one.
        if noise is None:
            noise = torch.randn_like(x_zero)
        sqrt_alphas_bar = extract(self.sqrt_alphas_bar, t, x_zero.shape)
        sqrt_one_minus_alphas_bar = extract(self.sqrt_one_minus_alphas_bar, t, x_zero.shape)
        x_t = sqrt_alphas_bar * x_zero + sqrt_one_minus_alphas_bar * noise
        return x_t

    def p_losses(self, denoise_model, x_zero, t, noise=None, loss_type="l1"):
        """
        Algorithm 1 (Training) of the paper.
        """
        # TODO (2.2): compute the input to the network using the forward diffusion process and predict the noise using the model; if noise is None, you will need to create a new noise vector, otherwise use the provided one.

        if loss_type == 'l1':
            # TODO (2.2): implement an L1 loss for this task
            loss = None
        elif loss_type == 'l2':
            # TODO (2.2): implement an L2 loss for this task
            loss = None
        else:
            raise NotImplementedError()

        return loss
