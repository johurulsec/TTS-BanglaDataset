# Bangla TTS Fine-tuning Analysis

## 1. Model Choice
The project supports multiple strategies, but the primary recommendation is:
- **Architecture**: **VITS (Variational Inference with adversarial learning for end-to-end Text-to-Speech)**
- **Open-Source Base**: **facebook/mms-tts-ben** (HuggingFace)
- **Rationale**: VITS is an end-to-end model that combines a variational autoencoder, a flow-based module, and a GAN-based decoder. It produces high-fidelity, natural-sounding audio and is more efficient than multi-stage systems (like Tacotron2 + HiFi-GAN).

## 2. Hyperparameter Configuration
The fine-tuning experiments use modular hyperparameters:
- **Learning Rate**: `1e-4` to `5e-5` (Lower for fine-tuning)
- **Batch Size**: `32` or `16` (depending on VRAM)
- **Epochs**: `50` to `200`
- **Optimizer**: `AdamW`
- **Scheduler**: `ExponentialLR` with `0.999` gamma

## 3. Performance Analysis
The project evaluates models using:
- **Objective Metrics**:
  - **MCD (Mel-Cepstral Distortion)**: Measures the spectral envelope distance between natural and synthesized speech. Lower is better.
  - **PESQ (Perceptual Evaluation of Speech Quality)**: Estimates human perceived quality. Higher (up to 4.5) is better.
- **Subjective Metrics**:
  - **Naturalness (MOS)**: Human score for human-like flow.
  - **Accent Fidelity**: Accuracy of the specific Bangla dialect/accent.

## 4. Reproducible Workflow
1. **Preprocessing**: Normalized Bangla text (BNLP-based).
2. **Strategy**: Selected `HuggingFaceModel` for MMS-TTS fine-tuning.
3. **Logging**: All results stored in `logs/experiments.db`.
4. **Checkpointing**: Models are saved periodically to the `outputs/checkpoints` directory.
