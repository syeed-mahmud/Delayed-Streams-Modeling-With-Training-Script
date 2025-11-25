import inspect
import moshi.models.tts
import moshi.models.lm
import torch

print("=== moshi.models.tts.TTSModel ===")
try:
    print(inspect.getsource(moshi.models.tts.TTSModel))
except Exception as e:
    print(f"Could not get source: {e}")
    print(dir(moshi.models.tts.TTSModel))

print("\n=== moshi.models.lm.LMModel ===")
try:
    # Assuming there is an LM model underlying
    print(inspect.getsource(moshi.models.lm.LMModel))
except Exception as e:
    print(f"Could not get source: {e}")
