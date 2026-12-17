# Phase 09: Computer vision and multimodal AI

**What was built**

* `cognivex_ml.vision` (NumPy): convolution (equal to SciPy), Gaussian blur, Sobel edges,
  histogram equalisation, Otsu thresholding, 4/8-connected components (equal to SciPy), IoU,
  NMS, **average precision**, template-matching **OCR**, the **diffusion** forward process, and
  video motion detection.
* `apps/api/modules/vision` (PyTorch + Pillow): synthetic bearing-face inspection images, a
  **CNN vs tiny ViT** comparison, label-free **defect localisation** by template differencing,
  a **transfer-learning** study, safe image upload, and serial-number OCR.

---

## 1. Images as tensors and classical processing

An image is an H×W (grayscale) or H×W×3 array. OpenCV uses uint8 **BGR**, PyTorch float
**C×H×W**, and Pillow/NumPy H×W×C RGB. Most real bugs are layout or range mismatches.

| Operation | Purpose | File |
|---|---|---|
| Convolution | Weighted neighbourhood sum: the basis of blur, edges and CNNs | `filters.convolve2d` |
| Gaussian blur | Denoise before differentiating | `gaussian_kernel` |
| Sobel | Gradient dI/dx, dI/dy → edges | `sobel` |
| Histogram equalisation | Spread contrast via the CDF | `equalize_histogram` |
| Otsu | Automatic threshold maximising between-class variance | `otsu_threshold` |
| Connected components | Group foreground pixels into objects | `connected_components` |

**Measured pitfalls:**

* **Otsu** drifted low (0.34) when the foreground was about 6% of pixels, letting noise specks
  through. The fix was to filter components by area.
* **4-connectivity** shattered one-pixel diagonal cracks into single pixels. 8-connectivity
  keeps them connected.

## 2. CNNs vs Vision Transformers

* **CNN:** local kernels shared across positions give translation equivariance and few
  parameters (14k here). Pooling gives some invariance.
* **ViT:** cut the image into 4×4 patches, embed each as a token, and add position embeddings
  and a [CLS] token, then run a transformer encoder. Weak inductive bias means it needs lots of
  data or pre-training.

**Actual results** (1,200 train / 400 test, 30 epochs, CPU):

| Model | Params | Accuracy | Defect F1 | CPU latency |
|---|---|---|---|---|
| SmallCNN (global max pool) | 14,274 | **0.975** | 0.974 | 0.28 ms |
| TinyViT | 42,098 | 0.763 | 0.741 | 0.48 ms |

With 600 images and 15 epochs, the CNN still reached 0.96, while the ViT stayed at chance
(0.51). That is the data-hunger gap in action.

**Two bugs found while building this, and worth remembering:**

1. **Invisible labels.** Dents placed on the dark background couldn't be seen, but were still
   labelled "defect". The CNN sat at chance. A label must be supported by the pixels; there is
   now a test for that.
2. **Average vs max pooling.** A defect covers about 5 of 1,024 pixels, so global average
   pooling diluted it and training was unstable (0.91 at 10 epochs, then back to 0.51 at 15).
   "Is there a defect anywhere?" is an existence question, so **global max pooling** fits it,
   and it converged reliably.

## 3. Localisation: template differencing, IoU and AP

With fixed camera pose, the mean "golden" OK image and per-pixel std define normal.
Normalised |image − mean| / std above z = 3.5 gives anomalous pixels, then connected components
(8-connected) give a box. It needs **no defect labels**, only good parts.

* **IoU** = intersection / union. **NMS** removes duplicate boxes. **AP** integrates the
  interpolated precision-recall curve.

| Defect | Mean IoU | Hit rate (IoU ≥ 0.5) |
|---|---|---|
| Dent | 0.93 | 0.99 |
| Scratch | 0.41 | 0.47 |
| Crack (1-px line) | 0.15 | 0.05 |

Overall AP@0.5 is 0.49, and the false-alarm rate on good parts is 3.5%. **Honest reading:**
blob-like defects are easy; thin cracks lose their contrast to blur and noise. The fix is a
learned segmentation model (U-Net) or line detectors, not more threshold tuning.

**Detectors you should know:** two-stage detectors (Faster R-CNN: region proposals + per-region
classification), one-stage detectors (YOLO, SSD: dense predictions + NMS) and transformer
detectors (DETR: set prediction with Hungarian matching, no NMS). **Segmentation:** semantic
(per-pixel class), instance (Mask R-CNN), and promptable (SAM).

## 4. Transfer learning

Task: classify the defect *type* on the target part with only **60 labels**.

| Approach | Accuracy |
|---|---|
| Pretrained on a **related product line** (4-class task), frozen + new head | **0.963** |
| Same pretrained network, full fine-tune | 0.917 |
| Our own **binary** defect model's features, frozen + new head | 0.570 |
| From scratch | 0.670 |
| Chance | 0.333 |

Lessons:

* Transfer works when the **source task forced the features the target needs**. The binary
  "defect yes/no" model learned "something's wrong", not which kind: a linear probe on its
  features managed only 48%.
* With very few labels, **freeze** the backbone. Full fine-tuning overfits, and at 30 labels
  it scored worse than training from scratch.
* `requires_grad=False` does **not** freeze BatchNorm running statistics. Frozen modules must
  stay in `eval()`. Forgetting this sent the first version to chance level.

## 5. OCR

`ocr.py`: binarise (Otsu), segment glyphs by column projection, then match against a 5×7 font
by normalised cross-correlation. A bug found by a test: segmentation crops glyphs to their ink,
so a narrow "1" was stretched to full width and matched poorly. The fix was to crop the
templates the same way. Modern OCR (Tesseract LSTM, TrOCR, PaddleOCR) uses CNN/transformer
encoders with CTC or seq2seq decoding and handles arbitrary fonts and layouts.

## 6. Multimodal models (concepts)

* **CLIP:** an image encoder and a text encoder trained contrastively so matching image–caption
  pairs have high cosine similarity (InfoNCE over the batch). This enables zero-shot
  classification: compare an image with the prompts "a photo of a cracked bearing" and "a photo
  of a good bearing".
* **Vision-language models** (LLaVA, GPT-4o-style): a vision encoder produces patch tokens, a
  projector maps them into the LLM's embedding space, and the LLM attends over image and text
  tokens.
* **Diffusion** (`diffusion.py`): forward noising
  \(x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon\). A network learns to predict
  ε (MSE), and sampling reverses the chain. The tests check that the variance is preserved and
  that x₀ can be recovered exactly given ε. Stable Diffusion runs this in a VAE latent space,
  conditioned on text via cross-attention, with classifier-free guidance.
* **Video:** frame differencing and running-average background subtraction (`video.py`).
  Learned video models add temporal convolution or attention.

## 7. Production concerns

| Endpoint | Role |
|---|---|
| `POST /v1/vision/train` | admin |
| `POST /v1/vision/inspect` (multipart image) | viewer; returns defect probability, verdict, `needs_review` band, box, anomaly score |
| `POST /v1/vision/ocr` | viewer |

**Upload security:**

* At most 2 MB is read, never unbounded.
* The format is checked from the **content** (PNG/JPEG/BMP only), not the filename.
* Pillow's decompression-bomb limit (`MAX_IMAGE_PIXELS`) is enforced.
* Invalid input returns 422, never a 500.

## 8. Interview questions

1. Why does a CNN need far less data than a ViT? What makes ViTs win at scale?
2. Global average vs max pooling for "is there a tiny defect anywhere?": which, and why?
3. Compute the IoU of (0,0,2,2) and (1,1,3,3). Why does NMS need an IoU threshold?
4. Walk through AP's interpolated precision envelope. Why is it monotone?
5. Your frozen-backbone fine-tune collapses to chance. Name the BatchNorm cause.
6. When does transfer learning *not* help? Give an example from this phase.
7. How does CLIP do zero-shot classification?
8. Explain the diffusion forward process and what the network is trained to predict.
9. List three security checks for an image-upload endpoint.
