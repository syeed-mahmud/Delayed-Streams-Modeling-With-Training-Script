import inspect
from moshi.models.tts import StateMachine

print("=== moshi.models.tts.StateMachine ===")
try:
    print(inspect.getsource(StateMachine))
except Exception as e:
    print(f"Could not get source: {e}")
