from abc import ABC, abstractmethod
import torch

class TTSModel(ABC):
    """
    Abstract base class for TTS models using the Strategy pattern.
    Each model must implement train, synthesize, and save methods.
    """
    @abstractmethod
    def train(self, dataset, config):
        pass

    @abstractmethod
    def synthesize(self, text: str, output_path: str):
        pass

    @abstractmethod
    def save(self, path: str):
        pass

    @abstractmethod
    def load(self, path: str):
        pass
