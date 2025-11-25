import inspect
from moshi.models.tts import script_to_entries, Entry

print("=== moshi.models.tts.script_to_entries ===")
try:
    print(inspect.getsource(script_to_entries))
except Exception as e:
    print(f"Could not get source: {e}")

print("\n=== moshi.models.tts.Entry ===")
try:
    print(inspect.getsource(Entry))
except Exception as e:
    print(f"Could not get source: {e}")
