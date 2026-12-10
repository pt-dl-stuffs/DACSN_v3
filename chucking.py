

from dataclasses import dataclass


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
        # note: v = byte_value, k = char_index
        boundaries = [(0, 0)]
        token_byte_pos = 0
        for token_index, token_id in enumerate(token_ids, start=1):
            token_byte_pos += len(self.encoding.decode_single_token_bytes(token_id))
            if token_byte_pos in byte_to_char:
                boundaries.append((token_index, byte_to_char[token_byte_pos]))
        
        
        # NOTE: token count may not match character count if the last token is a partial token, so we need to ensure the last boundary matches the end of the text
        if boundaries[-1][1] != len(text):
            boundaries.append((len(token_ids), len(text)))
        else:
            boundaries[-1] = (len(token_ids), len(text))
        return boundaries
    
    def largest_prefix_end(self, text: str, token_limit: int) -> str:
        # -> largest_prefix_ending_within_token_limit
        if not text or token_limit <= 0:
            return 0
        
        boundaries = self.token_boundaries(text)
        candinates = [char_end for token_count, char_end in boundaries if token_count <= token_limit]
        
        # NOTE: The largest token-boundary candidate is normally the answer
        #       Check the actual independently-tokenized substring and step backward if a boundary changes BPE (Byte Pair Encoding) tokenization
        for char_end in reversed(candinates):
            if self.get_count(text[:char_end]) <= token_limit:
                return char_end
        
        # NOTE: If no candidate is valid, return the largest boundary that is less than or equal to the token limit
        for char_end in range(1, len(text) + 1):
            if self.get_count(text[:char_end]) > token_limit:
                return char_end
        raise ValueError("Không thể tạo chunk trong giới hạn token đã đặt!!")

@dataclass(forzen=True)
class Chunk:
    text: str
    token_count: int
    chunk_id: str
    method: str
    start: int  # Dùng inclusive(-> Có bao gồm vị trí đó) for start
    end: int    # và exclusive( -> Không bao gồm vị trí đó) for end

def _new_chunk(source_text: str, start: int, end: int, method: str, counter: TokenCounter, index: int) -> Chunk:
    if not (0 <= start < end <= len(source_text)):
        raise ValueError(f"Khoảng chunk không hợp lệ: start={start}, end={end}")
    piece = source_text[start:end]
    return Chunk(
        text=piece,
        token_count=counter.get_count(piece),
        chunk_id=f"{method}_{index:04d}",
        method=method,
        start=start,
        end=end
    )