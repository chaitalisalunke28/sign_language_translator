import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class LLMTranslator:
    def __init__(self):
        """
        Initializes the LLM translator. If GROQ_API_KEY is found, it prepares
        the Groq client for real-time translation. Otherwise, it falls back
        to a robust offline heuristic engine.
        """
        self.api_key = os.getenv("GROQ_API_KEY")
        self.client = None
        
        # Check if key is set and is not a placeholder
        if self.api_key and "your_groq" not in self.api_key:
            self.set_api_key(self.api_key)

    def set_api_key(self, api_key):
        """
        Dynamically updates the Groq API key and client from the Streamlit UI.
        """
        if api_key and api_key.strip() and "your_groq" not in api_key:
            try:
                from groq import Groq
                self.api_key = api_key.strip()
                self.client = Groq(api_key=self.api_key)
                print("[LLMTranslator] Successfully initialized Groq Client dynamically.")
                return True
            except Exception as e:
                print(f"[LLMTranslator] Failed to load Groq Client: {e}")
        else:
            self.api_key = None
            self.client = None
        return False

    def split_into_clauses(self, words):
        """
        Splits a sequence of gloss words into individual sub-clauses based on 
        conjunctions (AND) and subject/verb boundaries.
        """
        clauses = []
        current = []
        
        pronouns = {"I", "YOU", "HE", "SHE", "WE", "THEY"}
        verbs = {"FEEL", "WANT", "NEED", "GO", "COME", "HAVE"}
        
        for w in words:
            if w == "AND":
                if current:
                    clauses.append(current)
                    current = []
            elif w in pronouns and current and any(v in current for v in verbs) and current[-1] not in {"WANT", "NEED", "HAVE", "LIKE", "LOVE", "GO", "COME", "TO"}:
                clauses.append(current)
                current = [w]
            elif w in verbs and current and any(v in current for v in verbs) and current[-1] != "TO":
                clauses.append(current)
                current = [w]
            else:
                current.append(w)
                
        if current:
            clauses.append(current)
            
        return clauses

    def format_list(self, items):
        """
        Converts a list of string items into a grammatically correct English string list.
        E.g., ["apple", "orange", "banana"] -> "apple, orange, and banana"
        """
        if not items:
            return ""
        if len(items) == 1:
            return items[0]
        if len(items) == 2:
            return f"{items[0]} and {items[1]}"
        return ", ".join(items[:-1]) + ", and " + items[-1]

    def translate_single_clause(self, words):
        """
        Translates a single, segmented logical clause of gloss words.
        """
        if not words:
            return ""
            
        base_mappings = {
            "THANKYOU": "thank you",
            "EXCUSEME": "excuse me",
            "GOODBYE": "goodbye",
            "HELLO": "hello",
            "YES": "yes",
            "NO": "no",
            "PLEASE": "please",
            "SORRY": "sorry",
            "WELCOME": "welcome",
            "DONTKNOW": "I do not know",
            "HELP": "help"
        }
        
        if len(words) == 1:
            word = words[0]
            if word in base_mappings:
                return base_mappings[word]
            return word.capitalize()
            
        fuzzy_rules = [
            ({"NEED", "GO", "HOSPITAL"}, "I need to go to the hospital"),
            ({"PLEASE", "GIVE", "WATER"}, "please give me some water"),
            ({"I", "WANT", "HOME"}, "I want to go home"),
            ({"NEED", "HOSPITAL"}, "I need to go to the hospital"),
            ({"NEED", "DOCTOR"}, "I need a doctor"),
            ({"GO", "BATHROOM"}, "I need to go to the bathroom"),
            ({"WHERE", "BATHROOM"}, "where is the bathroom"),
            ({"WHERE", "HOSPITAL"}, "where is the hospital"),
            ({"WHERE", "DOCTOR"}, "where is the doctor"),
            ({"GO", "SCHOOL"}, "I am going to school"),
            ({"GO", "STORE"}, "I am going to the store"),
            ({"HELP", "ME"}, "please help me"),
        ]
        
        words_set = set(words)
        for rule_keywords, sentence in fuzzy_rules:
            if rule_keywords.issubset(words_set):
                return sentence
                
        pronoun_map = {"I": "I", "YOU": "you", "HE": "he", "SHE": "she", "WE": "we", "THEY": "they", "MY": "my", "YOUR": "your"}
        pronouns = [w for w in words if w in pronoun_map]
        pronoun = pronouns[0] if pronouns else "I"
        
        be_verb = "am" if pronoun == "I" else "is" if pronoun in ["HE", "SHE", "IT"] else "are"
        have_verb = "have" if pronoun in ["I", "YOU", "WE", "THEY"] else "has"
        want_verb = "want" if pronoun in ["I", "YOU", "WE", "THEY"] else "wants"
        need_verb = "need" if pronoun in ["I", "YOU", "WE", "THEY"] else "needs"
        
        question_words = [w for w in words if w in ["WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHO", "WHICH"]]
        if question_words:
            q = question_words[0]
            if "BATHROOM" in words:
                return "where is the bathroom" if q == "WHERE" else f"{q.lower()} is the bathroom"
            if "HOSPITAL" in words and q == "WHERE":
                return "where is the hospital"
            if "STORE" in words and q == "WHERE":
                return "where is the store"
            if "SCHOOL" in words and q == "WHERE":
                return "where is the school"
                
            if "GO" in words or "COME" in words:
                target_pronoun = pronoun_map.get(pronoun, "you")
                target_be = "am" if target_pronoun == "I" else "is" if target_pronoun in ["he", "she"] else "are"
                verb_ing = "going" if "GO" in words else "coming"
                return f"{q.lower()} {target_be} {target_pronoun} {verb_ing}"
                
            if "FEEL" in words:
                target_pronoun = pronoun_map.get(pronoun, "you")
                target_be = "am" if target_pronoun == "I" else "is" if target_pronoun in ["he", "she"] else "are"
                return f"{q.lower()} {target_be} {target_pronoun} feeling"
                
            if "WANT" in words or "NEED" in words:
                target_pronoun = pronoun_map.get(pronoun, "you")
                do_verb = "do" if target_pronoun in ["I", "you", "we", "they"] else "does"
                action = "want" if "WANT" in words else "need"
                return f"{q.lower()} {do_verb} {target_pronoun} {action}"
                
            q_idx = words.index(q)
            other_words = [w.lower() for i, w in enumerate(words) if i != q_idx and w not in ["QUESTION"]]
            return f"{q.capitalize()} " + " ".join(other_words)

        if "GO" in words or "COME" in words:
            verb_ing = "going" if "GO" in words else "coming"
            dest = ""
            if "HOME" in words:
                dest = "home"
            elif "SCHOOL" in words:
                dest = "to school"
            elif "STORE" in words:
                dest = "to the store"
            elif "HOSPITAL" in words:
                dest = "to the hospital"
            elif "BATHROOM" in words:
                dest = "to the bathroom"
                
            subj = pronoun_map.get(pronoun, "I").capitalize() if pronoun == "I" else pronoun_map.get(pronoun, pronoun.lower())
            if dest:
                return f"{subj} {be_verb} {verb_ing} {dest}"
            else:
                return f"{subj} {be_verb} {verb_ing}"

        if "FEEL" in words:
            all_adjectives = {"TIRED", "HAPPY", "SAD", "HOT", "COLD", "BAD", "GOOD", "SICK", "ANGRY"}
            adjectives = []
            for w in words:
                if w in all_adjectives:
                    adjectives.append(w.lower())
            subj = pronoun_map.get(pronoun, "I")
            very = " very" if "VERY" in words else ""
            
            if adjectives:
                adj_phrase = self.format_list(adjectives)
                return f"{subj} {be_verb} feeling{very} {adj_phrase}"
            else:
                return f"{subj} {be_verb} feeling{very}"

        if "WANT" in words or "NEED" in words:
            verb = want_verb if "WANT" in words else need_verb
            subj = pronoun_map.get(pronoun, "I")
            
            action_verbs = []
            for w in words:
                if w == "EAT":
                    action_verbs.append("to eat")
                elif w == "DRINK":
                    action_verbs.append("to drink")
                elif w == "GO":
                    action_verbs.append("to go")
                elif w == "HELP":
                    action_verbs.append("to help")
                
            nouns = []
            for w in words:
                if w == "WATER":
                    nouns.append("some water")
                elif w == "FOOD":
                    nouns.append("some food")
                elif w == "MEDICINE":
                    nouns.append("some medicine")
                elif w == "HELP" and not action_verbs:
                    nouns.append("some help")
                elif w == "HOME":
                    nouns.append("home")
                
            if action_verbs and nouns:
                actions_phrase = self.format_list(action_verbs)
                nouns_phrase = self.format_list(nouns)
                return f"{subj} {verb} {actions_phrase} {nouns_phrase}"
            elif action_verbs:
                actions_phrase = self.format_list(action_verbs)
                return f"{subj} {verb} {actions_phrase}"
            elif nouns:
                nouns_phrase = self.format_list(nouns)
                return f"{subj} {verb} {nouns_phrase}"
            else:
                remaining = [w.lower() for w in words if w not in ["WANT", "NEED", pronoun]]
                if remaining:
                    return f"{subj} {verb} " + " ".join(remaining)
                return f"{subj} {verb}"

        if "PAIN" in words or "HAVE" in words:
            subj = pronoun_map.get(pronoun, "I")
            if "PAIN" in words:
                body_parts = []
                for w in words:
                    if w == "STOMACH":
                        body_parts.append("stomach")
                    elif w == "HEAD":
                        body_parts.append("head")
                    elif w == "BODY":
                        body_parts.append("body")
                    
                if body_parts:
                    parts_mapped = []
                    for bp in body_parts:
                        if bp == "head":
                            parts_mapped.append("a headache")
                        else:
                            possessive = "my" if pronoun in ["I", "MY"] else "their"
                            parts_mapped.append(f"pain in {possessive} {bp}")
                    return f"{subj} {have_verb} " + self.format_list(parts_mapped)
                return f"{subj} {have_verb} some pain"
            else:
                remaining = [w.lower() for w in words if w not in ["HAVE", pronoun]]
                if remaining:
                    return f"{subj} {have_verb} " + " ".join(remaining)
                return f"{subj} {have_verb}"

        translated_words = []
        for word in words:
            if word in base_mappings:
                translated_words.append(base_mappings[word])
            else:
                translated_words.append(word.lower())
        return self.format_list(translated_words)

    def translate_gloss(self, gloss_sequence):
        """
        Translates a sequence of sign language glosses into a natural English sentence.
        Only forms a full sentence when 2 or more words are combined. Single words are kept as simple clean terms.
        """
        if not gloss_sequence:
            return ""

        gloss_sequence = gloss_sequence.strip().upper()
        words = gloss_sequence.split()

        if len(words) == 1:
            base_mappings = {
                "THANKYOU": "Thank you",
                "EXCUSEME": "Excuse me",
                "GOODBYE": "Goodbye",
                "HELLO": "Hello",
                "YES": "Yes",
                "NO": "No",
                "PLEASE": "Please",
                "SORRY": "Sorry",
                "WELCOME": "Welcome",
                "DONTKNOW": "I do not know",
                "HELP": "Help"
            }
            word = words[0]
            if word in base_mappings:
                return base_mappings[word] + "."
            return word.capitalize() + "."

        if self.client is not None:
            try:
                chat_completion = self.client.chat.completions.create(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are an elite Sign Language interpreter. You will receive a series of "
                                "sign language glosses (which lack grammar, verb tenses, and prepositions). "
                                "Convert them into a completely natural, grammatically correct, and contextually "
                                "logical English sentence. Retain the exact meaning. Utilize ALL the concepts/words "
                                "provided, do not omit any. Output ONLY the translated sentence, nothing else."
                            )
                        },
                        {
                            "role": "user",
                            "content": gloss_sequence
                        }
                    ],
                    model="llama3-8b-8192",
                    temperature=0.3,
                    max_tokens=100
                )
                translation = chat_completion.choices[0].message.content.strip()
                if (translation.startswith('"') and translation.endswith('"')) or (translation.startswith("'") and translation.endswith("'")):
                    translation = translation[1:-1]
                return translation
            except Exception as e:
                print(f"[LLMTranslator] API translation error: {e}. Falling back to heuristics.")

        clauses = self.split_into_clauses(words)
        translated_clauses = []
        for clause in clauses:
            tr = self.translate_single_clause(clause)
            if tr:
                translated_clauses.append(tr)
                
        if not translated_clauses:
            return ""
            
        if len(translated_clauses) == 1:
            sentence = translated_clauses[0]
        else:
            cleaned_clauses = []
            for i, tc in enumerate(translated_clauses[:-1]):
                cleaned = tc.rstrip(".?")
                cleaned_clauses.append(cleaned)
            
            # Stitch with a comma and and
            sentence = ", and ".join(cleaned_clauses) + ", and " + translated_clauses[-1]
            
        is_question = any(q in words for q in ["WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHO", "WHICH"])
        if is_question:
            if not sentence.endswith("?"):
                sentence = sentence.rstrip(".?") + "?"
        else:
            if not sentence.endswith("."):
                sentence = sentence.rstrip(".?") + "."
                
        if sentence:
            sentence = sentence[0].upper() + sentence[1:]
            
        return sentence

if __name__ == "__main__":
    translator = LLMTranslator()
    test_gloss = "I FEEL TIRED BAD AND I HAVE PAIN STOMACH"
    print(f"Gloss: {test_gloss}")
    print(f"Translation: {translator.translate_gloss(test_gloss)}")

