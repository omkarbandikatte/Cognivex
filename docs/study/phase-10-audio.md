# Phase 10: Audio and speech

**What was built**

* `cognivex_ml.audio` (NumPy):
  * **DFT** and radix-2 **FFT** (both equal to NumPy)
  * windowed **STFT**, the **mel** scale and filterbank, **DCT-II** (equal to SciPy) and
    **MFCCs**
  * energy **VAD** with hangover, **autocorrelation pitch**, **DTW**
  * **CTC loss** (equal to PyTorch to 1e-9) and greedy CTC decoding
* `apps/api/modules/audio`:
  * a **formant synthesiser**, which doubles as the TTS engine
  * keyword recognition, comparing **DTW templates** with a **CNN on log-mel**
  * pitch-based **speaker diarization**
  * a **streaming** recogniser
  * WAV upload and download
  * a TTS → ASR round trip

---

## 1. Signals and the Fourier transform

Sound is pressure sampled at a rate `sr` (16 kHz for speech). By **Nyquist**, frequencies up to
sr/2 are representable; anything above aliases. That is why resampling down needs a low-pass
filter first. Our resampler only does linear interpolation, which is fine for upsampling and is
noted in the code.

\[ X[k]=\sum_{n=0}^{N-1}x[n]\,e^{-2\pi i kn/N} \]

* **DFT:** O(N²) as a matrix-vector product.
* **FFT:** split even and odd samples, recurse, then combine with twiddle factors: O(N log N).
  Tests prove both equal `np.fft.fft`.

## 2. From waveform to features

| Step | Why |
|---|---|
| Framing (25 ms, 10 ms hop) | Speech is roughly stationary over ~20–30 ms |
| Hann window | Tapers frame edges, reducing spectral leakage |
| \|FFT\|² (power spectrum) | Energy per frequency |
| Mel filterbank (40 bands) | Human-like frequency resolution: fine low, coarse high (tested: higher filters are wider) |
| log | Loudness perception; turns gain into an additive offset |
| DCT → MFCC | Decorrelates bands; low coefficients describe the vocal-tract envelope |
| CMVN | Per-utterance mean/variance normalisation per coefficient removes channel and noise floor |
| **Dither** | Tiny added noise avoids log(0) on digital silence |

**Measured pitfalls:**

* **Global vs per-band normalisation.** Global log-mel normalisation left each band's noise
  floor in, and CNN accuracy at 0 dB was 0.50. Per-band CMVN raised it substantially.
* **Dither.** TTS audio contains exact zeros. Their log energy dominated CMVN and turned "next"
  into "yes" until dither was added (as Kaldi does).

## 3. Voice activity detection

**File:** `speech.energy_vad`

Frames more than a margin above the noise floor count as speech. **Hangover** keeps the state
active for N frames, so the quiet stop consonants inside words ("t", "p") don't split them.

* Tuned on 15 recordings, a 6 dB margin with 150 ms hangover segmented 15/15 exactly (start
  error 11 ms), whereas 80 ms hangover split words.
* On **fresh** recordings it scored **12/15**. That gap is the honest cost of tuning on your
  evaluation data.
* Learned VADs (Silero, WebRTC) handle non-stationary noise far better.

## 4. Recognition: DTW vs neural

**DTW** aligns sequences spoken at different speeds by dynamic programming over a frame-cost
matrix, O(NM). Recognition is the nearest template.

**Actual results** (40 training speakers × 5 words × 4 takes; 10 *unseen* test speakers ×
5 words × 3 takes = 150 per SNR):

| SNR | DTW (seed 0 / 1) | CNN (seed 0 / 1) |
|---|---|---|
| 10 dB | 1.00 / 1.00 | 0.96 / 0.81 |
| 0 dB | 1.00 / 1.00 | 0.91 / 0.73 |
| −5 dB | 1.00 / 0.99 | 0.80 / 0.61 |
| −10 dB | 0.94 / 0.88 | 0.63 / 0.54 |
| −15 dB | 0.67 / 0.63 | 0.40 / 0.41 |
| Latency per utterance | ~14–18 ms | ~1 ms |

**Reading it honestly:**

* With 5 very different words and synthetic voices, nearest-template DTW is more accurate and
  more stable. The small CNN varies a lot with the random seed: it hasn't seen enough speaker
  variety to generalise reliably.
* DTW costs O(templates × N × M) per query, so it doesn't scale to large vocabularies or many
  speakers. Neural ASR does, and it wins decisively on real speech.
* The CNN uses **GroupNorm**. With BatchNorm, the running statistics lagged after ~150 steps,
  and eval-mode accuracy trailed train-mode accuracy (0.90 vs 0.98).

**Modern ASR:**

* **CTC** lets a network emit a label or blank per frame without frame alignments. The loss sums
  over all alignments with a forward recursion (implemented and checked against PyTorch).
* **RNN-T** (transducer) adds a label-dependent prediction network and is streaming-friendly.
* **Whisper** is an encoder-decoder transformer trained on 680k hours of weakly supervised,
  multilingual audio. It handles language identification and translation, but it isn't natively
  streaming: you chunk with overlap.
* **WER** = (substitutions + deletions + insertions) / reference words, computed with an edit
  distance.

## 5. Speaker diarization

"Who spoke when" = segment (VAD), then embed each segment, then cluster.

* **Embedding:** median log-pitch. A first attempt used MFCC statistics plus pitch, and scored
  **0.52** (chance), because MFCCs encode *what* was said, not *who*. Real systems use learned
  speaker embeddings (x-vectors, ECAPA-TDNN) trained to ignore content.
* **Choosing k:** silhouette score, with two safeguards found by testing:
  1. Clusters must differ by ≥ 8% in pitch. Standardising a few same-voice segments invented a
     second speaker.
  2. Each extra speaker beyond 2 must improve the silhouette by 0.1. Otherwise 8 points
     over-split into 3–4 speakers.
* **Result** on fresh two-speaker recordings: **0.95–0.96** permutation-invariant accuracy.
  Failures happen when the two voices' pitch differs by 1–2 Hz, which a pitch embedding can't
  separate.

## 6. TTS

Source-filter synthesis: glottal harmonics at f0 (or noise for unvoiced sounds), shaped by
formant resonances F1–F3. Speakers vary in pitch, vocal-tract length (formant scale) and
speaking rate. Modern TTS predicts mel spectrograms with a neural acoustic model (Tacotron,
FastSpeech, VITS), then turns them into a waveform with a neural vocoder (HiFi-GAN).

The `/synthesize` → `/transcribe` round trip is tested end to end.

## 7. Streaming

`StreamingRecogniser.feed(chunk)` processes 100 ms chunks:

1. Learn the noise floor from the first 250 ms.
2. Track the VAD state frame by frame.
3. Emit each word as soon as its segment closes.

Latency is the word's end plus the hangover, not the end of the recording. The test checks that
streaming output equals batch output. Production streaming runs over WebSockets/gRPC with
bounded buffers and back-pressure.

## 8. Endpoints and security

| Endpoint | Role | Notes |
|---|---|---|
| `POST /v1/audio/train` | admin | Trains the CNN and enrols DTW templates; per-SNR report |
| `POST /v1/audio/transcribe` | viewer | WAV in; segments with word, confidence, speaker, times |
| `POST /v1/audio/synthesize` | viewer | Vocabulary-only TTS → `audio/wav`; unknown words → 422 |

**Upload limits:**

* At most 10 MB is read, and audio is capped at 60 s.
* Only 16-bit PCM WAV is accepted.
* Stereo is downmixed and other sample rates are resampled.
* Malformed files return 422.

Voice is **biometric personal data**: diarization and speaker embeddings need consent,
retention limits and access control.

## 9. Interview questions

1. Why does a 16 kHz recording lose everything above 8 kHz? What happens if you downsample
   without a low-pass filter?
2. Walk through the MFCC pipeline and justify each step.
3. Why use a window before the FFT? What's spectral leakage?
4. How does CTC handle repeated characters like "ll" in "hello"?
5. When would DTW beat a neural model? When does it collapse?
6. Your diarizer invents a second speaker for one voice. Give two causes and fixes.
7. Why does the streaming recogniser's latency depend on the VAD hangover?
8. How is WER computed? Why can it exceed 100%?
9. What privacy obligations come with storing speaker embeddings?
