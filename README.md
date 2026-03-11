# Bangla TTS Fine-tuning Project

This project aims to fine-tune and evaluate various text-to-speech (TTS) architectures on the Bangla language dataset.

## Project Structure

- `src/`: Source code for preprocessing, model strategies, and evaluation.
  - `models/`: Strategy Pattern implementation for different TTS architectures.
  - `preprocessor.py`: Text normalization and audio preprocessing for Bangla.
  - `tts_manager.py`: Orchestrates training, synthesis, and experiment logging.
  - `evaluator.py`: Objective (MCD, PESQ, MOSNet) and subjective metrics.
- `main.py`: Main entry point demonstrating the workflow.
- `requirements.txt`: Project dependencies.
- `logs/`: SQLite database for tracking experiments and samples.

## Requirements

To install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset

1. Download the Bangla TTS dataset from Kaggle:
   [Comprehensive Bangla TTS Dataset](https://www.kaggle.com/datasets/mobassir/comprehensive-bangla-tts)
2. Extract the dataset into the `data/` folder.

## How to use

1. Run the `main.py` to test the pipeline:
   ```bash
   python main.py
   ```
2. Fine-tuning:
   Modify the `VITSModel` class in `src/models/vits_model.py` with actual fine-tuning code using the `Trainer` class from the `coqui-tts` library or a similar tool.

## Evaluation Metrics

The project evaluates model performance using:
- **Objective Metrics**:
  - **MCD (Mel Cepstral Distortion)**: Measures spectral envelope distance.
  - **PESQ (Perceptual Evaluation of Speech Quality)**: Evaluates speech quality.
  - **MOSNet**: Model-based Mean Opinion Score prediction.
- **Subjective Metrics**: Human evaluation for clarity, naturalness, and accent fidelity.

## Logging

All experiments and generated samples are automatically logged into a SQLite database (`logs/experiments.db`).

- `TTSExperiments`: Logs hyperparameters, train/val loss, and objective metrics.
- `GeneratedSamples`: Logs input text and synthesized audio file paths.

## Design Patterns

- **Strategy Pattern**: The `TTSManager` class allows for switching between different model architectures (`VITS`, `FastSpeech2`, `Tacotron2`, `EdgeTTSModel`) by injecting a concrete model strategy.
- **OOP**: The project uses an object-oriented approach with dedicated classes for `Preprocessor`, `Evaluator`, and `TTSManager`.
