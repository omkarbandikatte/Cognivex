"""Diffusion models: the forward (noising) process and the DDPM training target.

Forward process: q(x_t | x_0) = N( sqrt(abar_t) x_0, (1 - abar_t) I ), with
abar_t = prod_{s<=t} (1 - beta_s). Because this has a closed form, training samples a random t,
noises x_0 in one shot, and trains a network eps_theta(x_t, t) to predict the noise (MSE).
Sampling runs the learned reverse process from pure noise x_T ~ N(0, I) back to x_0.
Latent diffusion (Stable Diffusion) does this in a VAE's latent space, conditioned on text
embeddings (CLIP/T5) via cross-attention, with classifier-free guidance.
"""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def linear_beta_schedule(T: int = 1000, beta_1: float = 1e-4, beta_T: float = 0.02) -> FloatArray:
    return np.linspace(beta_1, beta_T, T)


def alpha_bar(betas: FloatArray) -> FloatArray:
    result: FloatArray = np.cumprod(1.0 - betas)
    return result


def q_sample(x0: FloatArray, t: int, abar: FloatArray, noise: FloatArray) -> FloatArray:
    result: FloatArray = np.sqrt(abar[t]) * x0 + np.sqrt(1.0 - abar[t]) * noise
    return result


def predict_x0(xt: FloatArray, t: int, abar: FloatArray, eps: FloatArray) -> FloatArray:
    """Invert q_sample given the (predicted) noise."""
    result: FloatArray = (xt - np.sqrt(1.0 - abar[t]) * eps) / np.sqrt(abar[t])
    return result
