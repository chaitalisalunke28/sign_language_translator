import sys
import os

# Add parent directory to path so we can import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.llm_translator import LLMTranslator

def test_translator():
    translator = LLMTranslator()
    
    test_cases = [
        ("I FEEL TIRED", "I am feeling tired."),
        ("I FEEL TIRED BAD", "I am feeling tired and bad."),
        ("I FEEL TIRED SICK BAD", "I am feeling tired, sick, and bad."),
        ("I HAVE PAIN STOMACH", "I have pain in my stomach."),
        ("I HAVE PAIN STOMACH HEAD", "I have pain in my stomach and a headache."),
        ("I HAVE PAIN STOMACH HEAD BODY", "I have pain in my stomach, a headache, and pain in my body."),
        ("I WANT FOOD WATER", "I want some food and some water."),
        ("I WANT EAT DRINK FOOD WATER", "I want to eat and to drink some food and some water."),
        ("I FEEL TIRED BAD AND I HAVE PAIN STOMACH", "I am feeling tired and bad, and I have pain in my stomach."),
        ("I FEEL TIRED SICK AND I WANT MEDICINE WATER", "I am feeling tired and sick, and I want some medicine and some water."),
        ("WHERE BATHROOM", "Where is the bathroom?"),
        ("WHAT YOU WANT", "What do you want?"),
    ]
    
    print("=" * 60)
    print("RUNNING OFFLINE GRAMMAR ENGINE VERIFICATION TESTS")
    print("=" * 60)
    
    all_passed = True
    for gloss, expected in test_cases:
        actual = translator.translate_gloss(gloss)
        status = "[PASS]" if actual == expected else "[FAIL]"
        if actual != expected:
            all_passed = False
        print(f"Gloss:    '{gloss}'")
        print(f"Expected: '{expected}'")
        print(f"Actual:   '{actual}'")
        print(f"Status:   {status}")
        print("-" * 60)
        
    if all_passed:
        print("ALL TESTS PASSED SUCCESSFULLY!")
    else:
        print("SOME TESTS FAILED! PLEASE CHECK THE LOGS.")

if __name__ == "__main__":
    test_translator()
