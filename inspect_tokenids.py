import inspect
import sys
try:
    from moshi.models.tts import TokenIds
except ImportError:
    # It might be defined in the same file but not exported in __init__?
    # Let's try to find where it is.
    import moshi.models.tts
    if hasattr(moshi.models.tts, 'TokenIds'):
        TokenIds = moshi.models.tts.TokenIds
    else:
        print("Could not find TokenIds in moshi.models.tts")
        sys.exit(1)

print("=== moshi.models.tts.TokenIds ===")
try:
    print(inspect.getsource(TokenIds))
except Exception as e:
    print(f"Could not get source: {e}")
    
print("\n=== TokenIds Instance Values (card=100) ===")
try:
    # Instantiate to see values
    t = TokenIds(100)
    print(t)
    for k, v in t.__dict__.items():
        print(f"{k}: {v}")
except Exception as e:
    print(f"Could not inspect instance: {e}")
