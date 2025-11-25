import torch
from moshi.models.loaders import CheckpointInfo
from moshi.models.tts import DEFAULT_DSM_TTS_REPO

def check_bangla():
    print("Loading tokenizer...")
    try:
        checkpoint_info = CheckpointInfo.from_hf_repo(DEFAULT_DSM_TTS_REPO)
        tokenizer = checkpoint_info.get_text_tokenizer()
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        return

    bangla_text = "আমার সোনার বাংলা, আমি তোমায় ভালোবাসি।"
    print(f"Testing text: {bangla_text}")
    
    tokens = tokenizer.encode(bangla_text)
    print(f"Tokens: {tokens}")
    
    decoded = tokenizer.decode(tokens)
    print(f"Decoded: {decoded}")
    
    # Check for unknown tokens (usually id 0 or similar, but let's see if it round-trips)
    if bangla_text == decoded:
        print("SUCCESS: Tokenizer supports Bangla!")
    else:
        print("WARNING: Tokenizer might not fully support Bangla (lossy round-trip).")

if __name__ == "__main__":
    check_bangla()
