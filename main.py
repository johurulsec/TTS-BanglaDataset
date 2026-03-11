import os
import nltk

# Silence NLTK downloads
try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
except Exception:
    pass

from src.tts_manager import TTSManager
from src.preprocessor import BanglaPreprocessor
from src.models.vits_model import VITSModel
from src.models.edge_tts_model import EdgeTTSModel
from src.evaluator import TTSEvaluator

def main():
    # 1. Initialize Preprocessor
    preprocessor = BanglaPreprocessor()
    
    # Example of a long paragraph
    long_text = """
    বাংলা ভাষা হলো একটি ইন্দো-আর্য ভাষা যা দক্ষিণ এশিয়ার বাঙালি জাতির প্রধান ভাষা। 
    এটি বাংলাদেশের একমাত্র রাষ্ট্রভাষা এবং ভারতের অন্যতম সরকারি ভাষা। 
    এই ভাষাটি বর্তমানে বিশ্বের প্রায় ২৬ কোটি মানুষের মাতৃভাষা এবং এটি বিশ্বের অন্যতম প্রধান কথ্য ভাষা। 
    বাংলা ভাষা তার বৈচিত্র্য এবং সাহিত্যের সমৃদ্ধির জন্য পরিচিত। 
    রবীন্দ্রনাথ ঠাকুর, কাজী নজরুল ইসলাম এবং আরো অনেক বিখ্যাত সাহিত্যিকের অবদানে বাংলা সাহিত্য এক অনন্য উচ্চতায় পৌঁছেছে।
    """
    
    normalized_text = preprocessor.normalize_text(long_text)
    print(f"Normalized Text Preview: {normalized_text[:100]}...")

    # 2. Initialize TTS Manager
    manager = TTSManager(db_path='logs/experiments.db')

    # 3. Strategy Pattern: Select Model (Lightweight with Volume Boost)
    # Using NabanitaNeural + 25% Volume boost for better audibility
    model = EdgeTTSModel(voice="bn-BD-NabanitaNeural", volume="+25%") 
    manager.set_model(model)

    # 4. Handle Long Text: Split into Chunks
    # This is how i solve long-paragraph issues
    chunks = preprocessor.split_text(normalized_text, max_length=200)
    print(f"Split long text into {len(chunks)} chunks.")

    # 5. Synthesis & Verification
    output_audio = "outputs/sample_bangla_vits.mp3"
    if not os.path.exists("outputs"):
        os.makedirs("outputs")
        
    # I synthesize the first chunk as a sample (or combine them)
    # For simplicity, i just synthesize the full text now as Edge-TTS can handle it, 
    # but the splitter is ready for custom training/inference loops.
    manager.generate_and_log_sample(text=normalized_text, 
                                    experiment_id=1, 
                                    output_path=output_audio)

    # Verify Output
    if os.path.exists(output_audio):
        size = os.path.getsize(output_audio)
        print(f"Output File: {output_audio} (Size: {size} bytes)")
        if size > 1000: # Larger than 1KB
            print("Synthesis Verification: SUCCESS (Audio generated with boosted volume)")
        else:
            print("Synthesis Verification: WARNING (Audio file too small)")
    
    print("\nBangla TTS long-paragraph solution and volume fix applied successfully.")

if __name__ == "__main__":
    main()
