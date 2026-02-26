# Uncertainty-Aware Time Series Prediction (AE-LSTM Prediction Network)

This repository contains an implementation of the uncertainty-aware time series forecasting framework described in:

**Deep and Confident Prediction for Time Series at Uber**
IEEE publication: https://ieeexplore.ieee.org/document/8215650

---

## Overview

The model is organized into three sequential stages:

### 1. LSTM Autoencoder with Variational Dropout

The first stage trains an LSTM-based autoencoder to learn compact latent representations of historical time-series data.

* Encoder: extracts latent temporal features
* Decoder: reconstructs sequences
* Variational dropout is applied to improve generalization and enable uncertainty estimation

Main implementation:

* `src/autoencoder_dropout.py`
* `src/variational_dropout.py`

Notebook:

* `model/01_Autoencoder_with_dropout_General.ipynb`

---

### 2. Prediction Network Training

The second stage trains a prediction network using the latent representation produced by the encoder.

* Uses encoded features as input
* Learns to forecast future values
* Fully connected prediction head

Main implementation:

* `src/prediction.py`

Notebook:

* `model/02_Prediction_General.ipynb`

---

### 3. Uncertainty-Aware Forecasting (Full Inference)

The final stage performs full inference using the trained autoencoder + prediction network.

* Runs end-to-end forecasting
* Uses dropout during inference to estimate predictive uncertainty
* Produces mean predictions and confidence intervals

Notebook:

* `model/03_Full_Inference_General.ipynb`

---

## Running the Pipeline

The pipeline is executed sequentially:

1. Train autoencoder
2. Train prediction network
3. Run full inference

You can run notebooks manually or use:

```
model/driver.ipynb
```

The driver executes notebooks in order and passes the `dataset_ID` variable through the shared kernel.

---

## Notes on Implementation

* The code structure follows the methodology from the referenced publication.
* This is notebook-based implementation for learning and experimentation.

---

## Citation

If you use this implementation, please cite the original publication:

> Deep and Confident Prediction for Time Series at Uber
> IEEE Xplore: https://ieeexplore.ieee.org/document/8215650

