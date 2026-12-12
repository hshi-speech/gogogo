"""Chinese text normalization for CER computation."""
import re
import unicodedata

_TAG_RE = re.compile(r"<\|[^|>]*\|>")
# Anything that is not a letter/number (Unicode categories L*, N*) is dropped.


def strip_tags(text: str) -> str:
    """Remove SenseVoice-style tags like <|zh|><|NEUTRAL|><|Speech|><|woitn|>."""
    return _TAG_RE.sub("", text or "")


def normalize(text: str) -> str:
    """strip tags, NFKC (fullwidth->halfwidth), lowercase, drop punctuation & whitespace."""
    text = strip_tags(text)
    text = unicodedata.normalize("NFKC", text).lower()
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N"):
            out.append(ch)
    return "".join(out)


def tokenize(text: str) -> list:
    """Normalize, then split into single characters ("C S" == "CS" -> ['c','s'])."""
    return list(normalize(text))


def to_char_string(text: str) -> str:
    """Space-joined characters, the format expected by meeteval word-level metrics."""
    return " ".join(tokenize(text))
