from typing import Dict, Optional, Tuple

class TrieNode:
    def __init__(self):
        self.children: Dict[str, "TrieNode"] = {}
        self.is_end: bool = False
        self.token_id: Optional[int] = None


class Trie:
    """
    Simple trie for longest-prefix matching over string tokens.
    """

    def __init__(self) -> None:
        self.root = TrieNode()

    def insert(self, token: str, token_id: int) -> None:
        raise NotImplementedError
    
    def logest_prefix(self, text: str, start: int = 0) -> Optional[Tuple[int, int]]:
        """
        Returns:
            (end_index, token_id) or None if prefix starting at `start`.
        """
        raise NotImplementedError