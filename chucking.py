

from dataclasses import dataclass
import re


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
    
def split_range(source: str,start: int, end: int, token_limit: int, counter: TokenCounter = None) -> list[tuple[int, int]]:
    # -> split_range_to_fit
    # NOTE: Split a range [start, end) into chunks of size `size` with optional `overlap`.
    # returns a list of (chunk_start, chunk_end) tuples
    ranges: list[tuple[int, int]] = []
    position = start
    while position < end:
        remaining_text = source[position:end]
        relative_end = counter.largest_prefix_end(remaining_text, token_limit)
        if relative_end <= 0:
            raise RuntimeError(f"Không thể tạo chunk trong giới hạn token đã đặt!!")
        next_position = position + relative_end
        ranges.append((position, next_position))
        position = next_position
    return ranges

def fixed_size_chunking(source: str, token_limit: int, overlap: int, counter: TokenCounter) -> list[Chunk]:
    # -> fixed_size_chunking_with_overlap
    # NOTE: Split a string into chunks of size `size` with optional `overlap`.
    # returns a list of Chunk objects
    if token_limit <= 0:
        raise ValueError(f"Giới hạn token phải lớn hơn 0, nhưng nhận được {token_limit}")
    if overlap < 0 or overlap >= token_limit:
        raise ValueError(f"Overlap phải >= 0 và < giới hạn token, nhưng nhận được {overlap}")
    if not source:
        return []
    
    chunks: list[Chunk] = []
    start = 0
    index = 0
    # NOTE: The main loop continues until the start index reaches the end of the source string
    while start < len(source):
        relative_end = counter.largest_prefix_end(source[start:], token_limit)
        end = start + relative_end
        chunks.append(_new_chunk(source, start, end, "fixed_size", counter, index))
        index += 1
        if end >= len(source):
            break
        if overlap == 0:
            start = end
            continue
        
        # NOTE: Find a safe character boundary approximately 'overlap' tokens before chunk end
        current_piece = source[start:end]
        boundaries = counter.token_boundaries(current_piece)
        total_tokens = counter.get_count(current_piece)
        target_token_count = max(0, total_tokens - overlap)
        # NOTE: Find the largest boundary that is less than or equal to the target token count
        possible = [(token_index, char_offset) for token_index, char_offset in boundaries
                    if 0 < char_offset < len(current_piece) 
                    and token_index <= target_token_count]
        
        if possible:
            # NOTE: Pick the largest boundary that is less than or equal to the target token count
            _, overlap_start_relative = possible[-1]
            # NOTE: Move start to the overlap position relative to the current chunk
            next_start = start + overlap_start_relative
        else:
            next_start = end  # No valid overlap found, move to the end of the current chunk
            
        if next_start <= start or next_start >= end:
            next_start = end  # Ensure we always make progress
        start = next_start
    
    validate_chunks(source, chunks, token_limit, allow_overlap=True, counter=counter)
    return chunks

def sentence_spans(source: str) -> list[tuple[int, int]]:
    # NOTE: Split a string into sentence spans using regex
    # NOTE: Regex (Regular Expression) is a sequence of characters that defines a search pattern, often used for string matching and manipulation.
    #       In this case, it is used to identify sentence boundaries based on punctuation marks like periods, exclamation points, and question marks followed by whitespace.
    if not source:
        return []
    boundaries = [match.end() for match in SENTENCE_BOUNDARY_RE.finditer(source)]
    spans = list[tuple[int, int]] = []
    start = 0
    for boundary in boundaries:
        spans.append((start, boundary))
        start = boundary
    if start < len(source):
        spans.append((start, len(source)))
    return spans or [(0, len(source))]

def _pack_atomic_spans(source: str, atomic_spans: list[tuple[int, int]], token_limit: int, counter: TokenCounter) -> list[Chunk]:
    # NOTE: Pack atomic spans into chunks without exceeding the token limit
    chunks: list[Chunk] = []
    current_start = None
    current_end = None
    current_token_count = 0
    index = 0
    
    for span_start, span_end in atomic_spans:
        span_text = source[span_start:span_end]
        span_token_count = counter.get_count(span_text)
        
        if current_start is None:
            # Start a new chunk
            current_start = span_start
            current_end = span_end
            current_token_count = span_token_count
        else:
            if current_token_count + span_token_count <= token_limit:
                # Extend the current chunk
                current_end = span_end
                current_token_count += span_token_count
            else:
                # Finalize the current chunk and start a new one
                chunks.append(_new_chunk(source, current_start, current_end, "sentence_packing", counter, index))
                index += 1
                current_start = span_start
                current_end = span_end
                current_token_count = span_token_count
    
    # Finalize the last chunk if it exists
    if current_start is not None:
        chunks.append(_new_chunk(source, current_start, current_end, "sentence_packing", counter, index))
    
    validate_chunks(source, chunks, token_limit, allow_overlap=False, counter=counter)
    return chunks
    