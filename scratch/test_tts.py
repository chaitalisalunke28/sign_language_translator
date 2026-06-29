import threading
import pyttsx3
import time

def test_tts():
    try:
        print("Starting TTS thread...")
        engine = pyttsx3.init()
        print("Engine initialized successfully!")
        engine.say("Hello from thread")
        engine.runAndWait()
        engine.stop()
        print("TTS thread finished successfully!")
    except Exception as e:
        print("Error in TTS thread:", str(e))

t = threading.Thread(target=test_tts)
t.start()
t.join()
print("Main thread finished")
