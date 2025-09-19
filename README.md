# Bayesian Inference Toolkit

An open-source Python library for advanced Bayesian statistical modeling and inference. This toolkit provides robust implementations of Markov Chain Monte Carlo (MCMC) methods and variational autoencoders (VAEs) to facilitate complex probabilistic modeling. It also includes a collection of example datasets to help users get started quickly.

## Features

*   **MCMC Samplers:** Implementations of various MCMC algorithms (e.g., Metropolis-Hastings, Gibbs sampling, Hamiltonian Monte Carlo) for flexible model fitting.
*   **Variational Autoencoders (VAEs):** Tools for approximate inference in complex models, particularly useful for high-dimensional data and deep learning contexts.
*   **Probabilistic Programming Interface:** A user-friendly API for defining custom Bayesian models.
*   **Example Datasets:** A curated collection of datasets to demonstrate the toolkit's capabilities and provide starting points for analysis.
*   **Visualization Tools:** Built-in functions for visualizing posterior distributions, trace plots, and model diagnostics.

## Installation

```bash
pip install bayesian-inference-toolkit
```

## Usage Examples

### Example 1: Simple Linear Regression with MCMC

```python
import bayesian_inference_toolkit as bit
import numpy as np
import matplotlib.pyplot as plt

# Generate synthetic data
np.random.seed(42)
X = np.random.rand(100, 1) * 10
y = 2 * X + 1 + np.random.randn(100, 1) * 2

# Define a simple linear model
model = bit.models.LinearRegression()

# Perform MCMC sampling
trace = bit.mcmc.sample(model, X, y, num_samples=1000, num_chains=4)

# Plot posterior distributions
bit.plots.plot_posterior(trace)
plt.show()
```

### Example 2: Variational Autoencoder for Image Data

```python
import bayesian_inference_toolkit as bit
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt

# Load MNIST dataset
(x_train, _), (x_test, _) = mnist.load_data()
x_train = x_train.astype('float32') / 255.
x_test = x_test.astype('float32') / 255.
x_train = x_train.reshape((len(x_train), np.prod(x_train.shape[1:])))
x_test = x_test.reshape((len(x_test), np.prod(x_test.shape[1:])))

# Define and train a VAE
vae = bit.vae.VariationalAutoencoder(input_dim=784, latent_dim=2)
vae.train(x_train, epochs=50, batch_size=128)

# Generate new samples
generated_images = vae.generate(num_samples=10)
plt.figure(figsize=(10, 2))
for i, image in enumerate(generated_images):
    ax = plt.subplot(1, 10, i + 1)
    plt.imshow(image.reshape(28, 28), cmap='gray')
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
plt.show()
```

## Contributing

We welcome contributions! Please see our `CONTRIBUTING.md` for more details.

## License

This project is licensed under the MIT License - see the `LICENSE` file for details.
