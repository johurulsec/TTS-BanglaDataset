import re
import nltk
from bnlp import BasicTokenizer, NLTKTokenizer

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
except Exception:
    pass

class BanglaPreprocessor:
    """
    Handles Bangla text normalization, cleaning, and phonemization.
    """
    def __init__(self):
        self.tokenizer = BasicTokenizer()

    def normalize_text(self, text: str) -> str:
        """
        Cleans the input text by removing unwanted characters, normalizing whitespace, etc.
        """
        # Basic cleaning
        text = text.strip()
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text)
        # Keep only Bangla characters, numbers, and basic punctuation
        # (U+0980 to U+09FF is the Bangla Unicode block)
        text = re.sub(r'[^\u0980-\u09FF0-9\s.,?!|।]', '', text)
        return text

    def split_text(self, text: str, max_length: int = 500):
        """
        Splits long paragraphs into smaller chunks based on Bangla punctuation (।).
        """
        sentences = text.split('।')
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence: continue
            
            if len(current_chunk) + len(sentence) < max_length:
                current_chunk += sentence + "। "
            else:
                chunks.append(current_chunk.strip())
                current_chunk = sentence + "। "
                
        if current_chunk:
            chunks.append(current_chunk.strip())
            
        return chunks

    def tokenize(self, text: str):
        """
        Tokenizes text into words or tokens.
        """
        return self.tokenizer.tokenize(text)

    def preprocess_audio(self, audio_path: str, sample_rate: int = 22050):
        """
        (Placeholder) Audio preprocessing such as trimming, resampling, and normalization.
        In a real scenario, use librosa or torchaudio here.
        """
        import librosa
        y, sr = librosa.load(audio_path, sr=sample_rate)
        # Apply normalization or silence removal
        y, _ = librosa.effects.trim(y)
        return y, sr
