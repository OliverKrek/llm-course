from typing import List, Iterable, Dict, Tuple
import re

def merge(corpus: List[List[int]], pair: Tuple[int, int], new_id: int) -> List[List[int]]:
    token_list = []
    for line in corpus:
        chunk_list = []
        i = 0
        while i < len(line):
            if i+1 < len(line) and (line[i], line[i+1]) == pair:
                chunk_list.append(new_id)
                i += 2
            else:
                chunk_list.append(line[i])
                i += 1
        token_list.append(chunk_list)
    return token_list

def regex_splitter(text, pattern):
    if not pattern:
        raise ValueError("Missing regex pattern")
    return re.findall(pattern, text)