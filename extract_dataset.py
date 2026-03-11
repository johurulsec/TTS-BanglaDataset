import zipfile
import os
import shutil

def extract_dataset(zip_path, extract_to):
    """
    Extracts the Kaggle ZIP and organizes it for the TTS project.
    """
    if not os.path.exists(zip_path):
        print(f"Error: ZIP file not found at {zip_path}")
        return

    print(f"Extracting {zip_path} to {extract_to}...")
    
    # Create target directory
    if not os.path.exists(extract_to):
        os.makedirs(extract_to)

    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    
    print("Extraction complete!")

    # Check for nested directories (Kaggle ZIPs often have them)
    # If the ZIP contains a single folder, move its contents up
    items = os.listdir(extract_to)
    if len(items) == 1 and os.path.isdir(os.path.join(extract_to, items[0])):
        nested_path = os.path.join(extract_to, items[0])
        print(f"Detected nested folder: {items[0]}. Moving contents...")
        for item in os.listdir(nested_path):
            shutil.move(os.path.join(nested_path, item), extract_to)
        os.rmdir(nested_path)

    print(f"Dataset is now ready at: {extract_to}")
    print("Contents:")
    for item in os.listdir(extract_to)[:5]: # Show first 5 items
        print(f" - {item}")

if __name__ == "__main__":
    ZIP_PATH = "D:/Dataset-TTS/archive.zip"
    EXTRACT_TO = "C:/Users/HP/Documents/tts_demo/data/bangla_dataset"
    extract_dataset(ZIP_PATH, EXTRACT_TO)
