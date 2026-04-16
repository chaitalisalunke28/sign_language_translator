import pyttsx3
import threading

class TTSEngine:
    def __init__(self):
        """
        Initializes the pyttsx3 Text-to-Speech engine.
        Pyttsx3 works offline and has basically 0 latency compared to cloud APIs.
        """
        self.base_rate = 150
        self.base_volume = 0.9
        
        # Test initialization just to cache available voices
        temp_engine = pyttsx3.init()
        voices = temp_engine.getProperty('voices')
        self.voice_id = voices[1].id if len(voices) > 1 else voices[0].id
        del temp_engine

    def apply_emotion_modifiers(self, engine, emotion):
        """
        Adjust pitch/rate roughly based on emotion label for a specific engine instance.
        """
        if emotion == "Happy":
            engine.setProperty('rate', 170)
            engine.setProperty('volume', 1.0)
        elif emotion == "Serious":
            engine.setProperty('rate', 130)
            engine.setProperty('volume', 0.8)
        elif emotion == "Question":
            engine.setProperty('rate', 150)
            engine.setProperty('volume', 0.9)
        else:
            # Neutral
            engine.setProperty('rate', 150)
            engine.setProperty('volume', 0.9)

    def speak_sync(self, text, emotion="Neutral"):
        """
        Blocking TTS call. We instantiate a new engine per thread to avoid 
        'run loop already started' crashes on Windows COM objects.
        """
        engine = pyttsx3.init()
        engine.setProperty('voice', self.voice_id)
        
        self.apply_emotion_modifiers(engine, emotion)
        print(f"[TTS] Speaking ('{emotion}'): {text}")
        engine.say(text)
        engine.runAndWait()
        
        # Cleanup
        engine.stop()
        
    def speak_async(self, text, emotion="Neutral"):
        """
        Non-blocking TTS call using threading so real-time video isn't paused.
        """
        thread = threading.Thread(target=self.speak_sync, args=(text, emotion))
        thread.start()

if __name__ == "__main__":
    tts = TTSEngine()
    tts.speak_sync("I am going to the store.", "Happy")
    tts.speak_sync("Where is the store?", "Question")
