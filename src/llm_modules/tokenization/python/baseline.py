from typing import List
import re

def whitespace_tokenization(text: str) -> List[str]:
    """Split on whitespace, basic baseline"""
    return text.strip().split()

def regex_tokenize(text: str) -> List[str]:
    """
    Regex-based tokenizer:
    - \w+   : sequences of word characters (letters, digits, underscore)
    - [^\w\s]: any non-word, non-whitespace character (punctuation, symbols)
    Whitespace is discarded.
    """
    pattern = r"\w+|[^\w\s]+"

    return re.findall(pattern, text, flags=re.UNICODE)

    
