

class TokenCounter:
    def __init__(self, prefer_tiktoken: bool = True):
        self.encoding = None
        self.backend = "regex_fallback"
        if prefer_tiktoken:
            try:
                import tiktoken
                
                self.encoding = tiktoken.get_encoding("cl100k_base")
                self.backend = "tiktoken:cl100k_base"
            except ImportError:
                pass

    def get_count(self, text: str) -> int:
        if not text:
            return 0
        if self.encoding is not None:
            return len(self.encoding.encode(text, disallowed_special=()))
        return sum(1 for _ in TOKEN_RE.finditer(text))

    def token_boundaries(self, text: str) -> list[tuple[int, int]]:
        if not text:
            return [(0, 0)]
        
        if self.encoding is None:
            matches = list(TOKEN_RE.finditer(text))
            boundaries: list[tuple[int, int]] = [(0, 0)]
            for index, match in enumerate(matches, start=1):
                boundaries.append((index, match.end()))
            if matches:
                boundaries[-1] = (len(matches), len(text))
            return boundaries
        
        token_ids = self.encoding.encode(text, disallowed_special=())
        char_to_byte: dict[int, int] = {0: 0}
        byte_pos = 0
        for char_index, char in enumerate(text, start=1):
            byte_pos += len(char.encode("utf-8"))
            char_to_byte[byte_pos] = char_index
        
        byte_to_char = {v: k for k, v in char_to_byte.items()}
        boundaries: list[tuple[int, int]] = [(0, 0)]