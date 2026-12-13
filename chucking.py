

from typing import Sequence
from dataclasses import dataclass
import re



TOKEN_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?。！？])\s+")

# NOTE: you need to install tiktoken! Just ask the coder how if u want the codes to properly running on ur pc
class TokenCounter:
    # __init__ method initializes the TokenCounter class, which counts the number of tokens in a string using either the tiktoken library or a regex fallback.
    def __init__(self, prefer_tiktoken: bool = True): # this is a class that counts the number of tokens in a string, using either the tiktoken library or a regex fallback
        self.encoding = None
        self.backend = "regex_fallback"
        if prefer_tiktoken:
            try:
                import tiktoken
                
                self.encoding = tiktoken.get_encoding("cl100k_base") 
                self.backend = "tiktoken:cl100k_base"
                # cl100k_base is the encoding used by OpenAI's GPT-4 and GPT-3.5 models, which is based on the Byte Pair Encoding (BPE) algorithm. 
                # It is designed to efficiently tokenize text into subword units, allowing for better handling of rare words and out-of-vocabulary terms.
            except ImportError:
                pass


    def get_count(self, text: str) -> int: # this is the number of tokens in the text
        if not text:
            return 0
        if self.encoding is not None:
            return len(self.encoding.encode(text, disallowed_special=()))
        return sum(1 for _ in TOKEN_RE.finditer(text))

    def token_boundaries(self, text: str) -> list[tuple[int, int]]: # this is a list of (token_count, char_offset) tuples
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
        
        token_ids = self.encoding.encode(text, disallowed_special=()) # tokenize the text into a list of token IDs using the encoding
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
        # NOTE: Find the largest prefix of `text` that fits within `token_limit` tokens, returning the character index of the end of that prefix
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
    text: str           # The text content of the chunk
    token_count: int    # The number of tokens in the chunk
    chunk_id: str       # A unique identifier for the chunk, typically including the method and index
    method: str         # The method used to create the chunk (e.g., "fixed_size", "sentence", "recursive")
    start: int          # The starting index of the chunk in the source text (inclusive)
    end: int            # The ending index of the chunk in the source text (exclusive)


# NOTE: _new_chunk is a helper function to create a Chunk object from a source text and specified start and end indices,
# along with the method used for chunking, a TokenCounter instance, and an index for unique identification.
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
    # -> "fixed_size_chunking_with_overlap"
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


def _pack_atomic_spans(source: str, atomic_spans: list[tuple[int, int]], token_limit: int, counter: TokenCounter, method: str) -> list[Chunk]:
    # NOTE: Greedily merge adjacent spans without crossing max_tokens
    if not atomic_spans:
        return []
    chunks: list[Chunk] = []
    current_start, current_end = atomic_spans[0]
    index = 1
    
    for span_start, span_end in atomic_spans[1:]:
        if span_start != current_end:
            raise AssertionError(f"Các đoạn nguyên tử không liên tiếp; có thể bị mất văn bản \nAtomic spans overlap: current_end={current_end}, next_start={span_start}")
        if counter.get_count(source[current_start:span_end]) <= token_limit:
            current_end = span_end
        else:
            chunks.append(_new_chunk(source, current_start, current_end, method, counter, index))
            index += 1
            current_start, current_end = span_start, span_end
    chunks.append(_new_chunk(source, current_start, current_end, method, counter, index))
    validate_chunks(source, chunks, token_limit, allow_overlap=False, counter=counter)
    return chunks


def sentence_chunking(source: str, token_limit: int, counter: TokenCounter) -> list[Chunk]:
    # NOTE: Keep sentence boundaries when possible, but split sentences if they exceed the token limit
    if token_limit <= 0:
        raise ValueError(f"Giới hạn token phải lớn hơn 0, nhưng nhận được {token_limit}")
    if not source:
        return []
    
    atomic: list[tuple[int, int]] = []
    # ->atomic spans are the smallest units that can be combined into chunks without exceeding the token limit
    for start, end in sentence_spans(source):
        if counter.get_count(source[start:end]) <= token_limit:
            atomic.append((start, end))
        else:
            # NOTE: Split the sentence into smaller chunks if it exceeds the token limit
            atomic.extend(split_range(source, start, end, token_limit, counter))
    return _pack_atomic_spans(source, atomic, token_limit, counter, "sentence")


def split_preserving_separators(source: str, start: int, end: int, separators: str) -> list[tuple[int, int]]:
    # NOTE: Split a range after each separator occurrence, keeping separator in the left part
    if not separators:
        return []
    segment = source[start:end]
    matches = list(re.finditer(f"[{re.escape(separators)}]", segment))
    if not matches:
        return []
    spans: list[tuple[int, int]] = []
    current = start
    for match in matches:
        boudary = start + match.end()
        if boudary > current:
            spans.append((current, boudary))
            current = boudary
    if current < end:
        spans.append((current, end))
    return spans if len(spans) > 1 else []


def recursive_atomic_spans(source: str,start: int, end: int, separators: str,level: int, token_limit: int, counter: TokenCounter) -> list[tuple[int, int]]:
    # NOTE: Recursively split a string into large spans using paragraph -> line -> sentence -> word separators
    if start >= end:
        return []
    if counter.get_count(source[start:end]) <= token_limit:
        return [(start, end)]
    if level >= len(separators):
        return split_range(source, start, end, token_limit, counter)
    
    parts = split_preserving_separators(source, start, end, separators[level])
    if not parts:
        return recursive_atomic_spans(source, start, end, separators, level + 1, token_limit, counter)
    
    result: list[tuple[int, int]] = []
    for part_start, part_end in parts:
        result.extend(recursive_atomic_spans(source, part_start, part_end, separators, level + 1, token_limit, counter))
    return result


def recursive_chunking(source: str, token_limit: int, counter: TokenCounter) -> list[Chunk]:
    # NOTE: Recursively split with a hard token limit, using a hierarchy of separators (paragraphs, lines, sentences, words) and falling back to fixed-size chunking if necessary
    if token_limit <= 0:
        raise ValueError(f"Giới hạn token phải lớn hơn 0, nhưng nhận được {token_limit}")
    if not source:
        return []
    
    separators = ["\n\n", "\n", ". ", "? ", "! ", "。", "！", "？", "; ", ": ", " "]  # Define the hierarchy of separators for recursive splitting
    atomic = recursive_atomic_spans(source, 0, len(source), separators, 0, token_limit, counter)
    return _pack_atomic_spans(source, atomic, token_limit, counter, "recursive")


def reconstruct_from_chunks(source: str, chunks: Sequence[Chunk]) -> str:
    # NOTE: Reconstruct the original string from a list of chunks, 
    #       ensuring that the chunks are consistent with the source text
    #       by removing any overlap!
    # NOTE: This function is useful for validating that the chunking process has not lost or altered any text from the original source.
    if not chunks:
        return "" if not source else ""
    
    ordered_chunks = sorted(chunks, key=lambda c: (c.start, c.end))
    cursor = 0
    pieces: list[str] = []
    for chunk in ordered_chunks:
        if chunk.start > cursor:
            raise AssertionError(f"Bị mất văn bản trong quá trình chunking: cursor={cursor}, chunk_start={chunk.start}")
        if chunk.start <= cursor:
            continue  # Skip overlapping chunks
        pieces.append(source[cursor:chunk.end])
        cursor = chunk.end
    if cursor < len(source):
        raise AssertionError(f"Bị mất phần cuối văn bản trong quá trình chunking: cursor={cursor}, source_length={len(source)}")
    return "".join(pieces)


# Validation function to ensure that the chunks are consistent with the source text and token counts
def validate_chunks(source: str, chunks: list[Chunk], token_limit: int, allow_overlap: bool, counter: TokenCounter) -> None:
    # NOTE: Check offsets, source text, and token counts,...
    if not source:
        if chunks:
            raise AssertionError("Văn bản rỗng nhưng lại có chunk(s) được tạo ra")
        return
    if not chunks:
        raise AssertionError("Không có chunk nào được tạo ra từ văn bản không rỗng")
    
    ordered_chunks = sorted(chunks, key=lambda c: (c.start, c.end))
    for chunk in ordered_chunks:
        if chunk.text != source[chunk.start:chunk.end]:
            raise AssertionError(f"Chunk text không khớp với văn bản nguồn: chunk_id={chunk.chunk_id}, start={chunk.start}, end={chunk.end}")
        actual_token_count = counter.get_count(chunk.text)
        if actual_token_count > token_limit:
            raise AssertionError(f"Token count vượt quá giới hạn: chunk_id={chunk.chunk_id}, token_count={actual_token_count}, limit={token_limit}")
        if chunk.token_count != actual_token_count:
            raise AssertionError(f"Token count không khớp: chunk_id={chunk.chunk_id}, token_count={chunk.token_count}, actual_token_count={actual_token_count}")
        
    # check later:
    if ordered_chunks[0].start != 0 or ordered_chunks[-1].end != len(source):
        raise AssertionError(f"Chunk đầu tiên không bắt đầu từ 0 hoặc chunk cuối cùng không kết thúc tại vị trí cuối cùng: start={ordered_chunks[0].start}, end={ordered_chunks[-1].end}")
    for previous, current in zip(ordered_chunks, ordered_chunks[1:]):
        if allow_overlap:
            if current.start > previous.end:
                raise AssertionError(f"Có khoảng trống giữa các chunk: previous_end={previous.end}, current_start={current.start}")
        elif current.start != previous.end:
            raise AssertionError(f"Chunk không overlap phải nối tiếp nhau, không được phép có khoảng hở hoặc chồng lấn: previous_end={previous.end}, current_start={current.start}")
        
    if reconstruct_from_chunks(source, ordered_chunks) != source:
        raise AssertionError("Ghép chunk (reconstruct_from_chunks) không khớp với văn bản nguồn")