# Phase 04: Deep learning

**What was built**

* `cognivex_ml.nn` (NumPy only): a reverse-mode **autograd** engine (`Tensor`), plus layers
  (`Linear`, `MLP`, `Dropout`, `Conv2d` via im2col, `LSTMCell`/`LSTM`), losses (MSE,
  cross-entropy, BCE-with-logits) and optimisers (SGD with momentum and weight decay, Adam).
* `apps/api/modules/neural` (PyTorch): an **LSTM** daily-demand forecaster evaluated against a
  seasonal-naive baseline, and an **autoencoder** that flags anomalous orders.

---

## 1. From perceptron to deep networks

A neuron computes \(a=\phi(w\cdot x+b)\). Without the non-linearity \(\phi\), stacked layers
collapse into one linear map. With it, a wide enough MLP can approximate any continuous
function (the universal approximation theorem). Depth makes that efficient by reusing
features.

| Activation | Formula | Notes |
|---|---|---|
| ReLU | \(\max(0,z)\) | Cheap, no saturation for z > 0; "dead" units at z ≤ 0 |
| tanh | \(\tanh z\) | Zero-centred; saturates, so gradients vanish |
| sigmoid | \(1/(1+e^{-z})\) | Outputs probabilities; saturates |

## 2. Backpropagation = the chain rule on a graph

**File:** `nn/autograd.py`

Every operation stores its inputs and a closure that maps the upstream gradient to its inputs'
gradients:

| Op | Forward | Backward (given upstream g) |
|---|---|---|
| add | \(a+b\) | \(g,\ g\) (then **un-broadcast**) |
| mul | \(ab\) | \(g\,b,\ g\,a\) |
| matmul | \(AB\) | \(gB^\top,\ A^\top g\) |
| tanh | \(t\) | \(g(1-t^2)\) |
| sigmoid | \(s\) | \(g\,s(1-s)\) |
| log | \(\log a\) | \(g/a\) |
| sum | \(\sum a\) | broadcast \(g\) back to `a`'s shape |

`backward()` builds a **topological order** and runs the closures in reverse, so each node's
gradient is complete before it's passed on. Gradients **accumulate** (`+=`) because a value can
feed several downstream ops. That's also why you must call `zero_grad()` every step.

**Verified:** every op is checked against central finite differences (`test_nn.py`), and a
small network's loss and gradients equal PyTorch's to 1e-10.

## 3. Losses

* **Cross-entropy from logits:** \(-\log\mathrm{softmax}(z)_y\), computed with log-softmax
  (max-shift for stability). The gradient with respect to the logits is
  \(\mathrm{softmax}(z)-\mathrm{onehot}(y)\).
* **BCE with logits:** \(\max(z,0)-zy+\log(1+e^{-|z|})\). It's exact and never overflows (the
  test uses logits of ±1000).

## 4. Optimisation, initialisation and regularisation

**File:** `nn/optim.py`

* **Momentum:** \(v\leftarrow\beta v+g,\ w\leftarrow w-\eta v\).
* **Adam:** \(m=\beta_1m+(1-\beta_1)g,\ v=\beta_2v+(1-\beta_2)g^2\), bias-corrected,
  \(w\leftarrow w-\eta\,\hat m/(\sqrt{\hat v}+\epsilon)\). It adapts the step size per
  parameter.
* **Initialisation** (`layers.py`): He \(\sigma^2=2/\text{fan\_in}\) for ReLU, Xavier
  \(\sigma^2=2/(\text{fan\_in}+\text{fan\_out})\) for tanh/sigmoid. In the test, activations
  keep their scale through 10 ReLU layers.
* **Regularisation:** weight decay (L2), inverted dropout (scale by \(1/(1-p)\) during training,
  so inference is unchanged), early stopping and gradient clipping (used in the LSTM trainer).
* **Batch normalisation** normalises activations per mini-batch. It allows higher learning
  rates. Know it for interviews; it isn't implemented here.

## 5. Convolutions

**File:** `Conv2d` in `layers.py`

Output size: \(\lfloor(H-k+2p)/s\rfloor+1\). **im2col** unfolds every \(k\times k\times C\)
receptive field into a row, so the whole convolution becomes **one matmul**
`patches @ W`. That's exactly how fast CPU/GPU convolution libraries work. Weight sharing gives
far fewer parameters than a dense layer, plus translation equivariance. The forward pass matches
`torch.nn.functional.conv2d`.

## 6. Recurrent networks and LSTMs

A plain RNN computes \(h_t=\tanh(W_xx_t+W_hh_{t-1})\). Backprop through time multiplies by
\(W_h\) at every step, so gradients **vanish or explode** exponentially. The **LSTM** cell state
updates *additively*, \(c_t=f\odot c_{t-1}+i\odot g\), which gives gradients a nearly
uninterrupted path. The forget-gate bias starts at 1, so the cell remembers by default. A
**GRU** merges the gates (update and reset) and has fewer parameters. **Seq2seq** and
**attention** (Phase 06) remove the fixed-size bottleneck.

## 7. Autoencoders, GANs and transfer learning

* **Autoencoder:** encoder → small bottleneck → decoder, trained to reconstruct its input.
  High reconstruction error means unusual input. **Pitfall found while building this:** a plain
  autoencoder *extrapolates*. The injected "fat-finger" orders (quantity 400–900) lie along the
  normal value/quantity direction, so it reconstructed them well and ranked them 158th–1527th
  of 1,875. Two fixes put all 5 in the top 5: **robust scaling** (median/IQR) and a **bounded
  decoder**, \(3\tanh(x/3)\), which can't reproduce extreme inputs.
* **VAE:** the encoder outputs a distribution, regularised towards N(0, I) by a KL term, which
  makes the decoder a generative model.
* **GAN:** a generator G and discriminator D play a min-max game,
  \(\min_G\max_D\ \mathbb E[\log D(x)]+\mathbb E[\log(1-D(G(z)))]\). It's prone to mode
  collapse and unstable training. Diffusion models (Phase 09) largely replaced GANs for images.
* **Transfer learning:** reuse a network pretrained on big data, then freeze early layers and
  fine-tune later ones. Phase 09 applies it to images.

## 8. Production: PyTorch in Cognivex

| Endpoint | What happens |
|---|---|
| `POST /v1/neural/demand/train` (admin) | 28-day window → 7-day LSTM; last 20% of days held out; scaler fitted on train only; gradient clipping; reports LSTM vs seasonal-naive MAE and `beats_baseline` |
| `GET /v1/neural/demand/forecast` | Loads the versioned model (SHA-256 verified) and forecasts the next 7 days |
| `GET /v1/neural/anomalous-orders` | Trains a 5→8→2→8→5 autoencoder on standardised order features and returns the top reconstruction errors |

**Actual result (Helio, held-out last 20% of days):** LSTM MAE **2.05** orders/day vs seasonal naive **2.32**, so the LSTM beats the baseline by about 12%. Whether the LSTM beats the baseline is reported, not assumed. On a few hundred daily points,
simple baselines are often competitive, and that's an important real-world lesson.

## 9. Interview questions

1. Walk through backprop for \(y=\tanh(xW+b)\) with an MSE loss. Which shapes do the gradients
   have?
2. Why must gradients be summed over broadcast dimensions?
3. Why compute cross-entropy from logits? What's its gradient with respect to the logits?
4. Explain He vs Xavier initialisation. What goes wrong with all-zero weights?
5. How does inverted dropout work, and why is nothing needed at inference time?
6. How does im2col turn convolution into a matmul? What's the memory cost?
7. Why do RNN gradients vanish? How does the LSTM cell state help?
8. Adam vs SGD with momentum: when might SGD generalise better?
9. Why can an autoencoder detect anomalies? What are its failure modes?
10. Your LSTM loses to seasonal naive. What would you try, and when would you just ship the
    baseline?
