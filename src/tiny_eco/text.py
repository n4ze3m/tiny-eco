import re
import unicodedata

_SPOKEN_SYMBOLS = set("%$&@+=#/\\<>*^~|£€")


def normalise_text(text):
    """Turns written text into the model's target form: lowercase letters, apostrophes and spaces.

    Returns None when the text cannot be mapped safely, for example when it has digits or symbols
    that are read aloud as words, or letters outside a-z.
    """
    t = unicodedata.normalize("NFKC", text).lower()
    t = t.replace("’", "'").replace("‘", "'")
    if any(c.isdigit() or c in _SPOKEN_SYMBOLS for c in t):
        return None
    if any(c.isalpha() and not ("a" <= c <= "z") for c in t):
        return None
    t = re.sub(r"[^a-z' ]", " ", t)
    words = [w.strip("'") for w in t.split()]
    words = [w for w in words if w]
    return " ".join(words) or None
