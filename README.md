# MNIST Convolutional Autoencoder

An educational deep learning lab using TensorFlow/Keras to reconstruct handwritten digit images and explore the effect of bottleneck size.

## Experiments
- Load MNIST (60,000 training and 10,000 test images), normalize pixels to [0, 1], and add a grayscale channel.
- Build a convolutional encoder and a decoder using transposed convolutions.
- Compare latent dimensions of 4 and 64.
- Train each model for 15 epochs with Adam, mean squared error, and a batch size of 64.
- Display original and reconstructed images.
- Feed Gaussian-noise-corrupted test images into the second trained model (noise factor 0.3).

## Recorded results

The original notebook includes saved training logs and image outputs.

| Latent dimension | Final reported validation MSE |
| --- | --- |
| 4 | 0.0285 |
| 64 | 0.0015 |

The larger representation achieved lower reconstruction error in these recorded runs. These are reconstruction losses, not classification accuracies.

## Run
Use Python with TensorFlow, NumPy, Matplotlib and Jupyter:
```bash
pip install -r requirements.txt
jupyter notebook mnist_autoencoder.ipynb
```

Run the notebook cells from top to bottom. The first run downloads MNIST. Training both experiments may take substantial time; a GPU can help. Dependencies are unpinned because the original execution environment was not recorded.

## Files
- `mnist_autoencoder.ipynb`: original LAB_6 notebook, renamed for this repository; code and saved outputs retained.
- `requirements.txt`: packages needed to run the notebook.

## Scope and limitations
This is a coursework experiment. The noisy-input section uses an autoencoder trained on clean-to-clean image pairs; it does not train a dedicated noisy-to-clean denoising autoencoder. The test partition is passed as validation data during training, so the reported values are not an independent final holdout evaluation. Random seeds are not fixed, and results may vary when rerun. The recorded runs were preserved from the supplied notebook and were not retrained for publication.
