# utils.py
import re
import nltk
from nltk.tokenize import sent_tokenize

# Ensure NLTK's sentence tokenizer is available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

def clean_text(text: str) -> str:
    """
    Basic cleaning:
    - Normalize whitespace
    - Remove control characters
    - Keep formulas, symbols as-is
    """
    if not isinstance(text, str):
        return ""

    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)

    # Remove weird PDF artifacts
    text = re.sub(r"•", "-", text)
    text = re.sub(r"ﬁ|ﬂ", "", text)  # common ligatures in academic PDFs

    return text.strip()


def split_by_headings(text: str):
    """
    Split text by common academic heading patterns.
    This helps chunk sections like:
    - Chapter 1
    - 1.2 Probability Basics
    - Definition 3.1
    - Theorem 5.4
    """
    headings = re.split(
        r"(Chapter\s+\d+|CHAPTER\s+\d+|Section\s+\d+\.\d+|\n?\d+\.\d+\s+[A-Z][A-Za-z]+|\n?Definition\s+\d+\.?\d*|\n?Theorem\s+\d+\.?\d*)",
        text,
        flags=re.IGNORECASE,
    )

    # Combine alternating splits: [text, heading, text, heading, text...]
    sections = []
    buffer = ""

    for part in headings:
        if re.match(
            r"(Chapter\s+\d+|CHAPTER\s+\d+|Section\s+\d+\.\d+|\d+\.\d+\s+[A-Z][A-Za-z]+|Definition\s+\d+|Theorem\s+\d+)",
            part,
            flags=re.IGNORECASE,
        ):
            # Save previous buffer if not empty
            if buffer.strip():
                sections.append(buffer.strip())
            buffer = part  # start new section with heading
        else:
            buffer += " " + part

    if buffer.strip():
        sections.append(buffer.strip())

    return sections


def chunk_text(text: str, max_words=250, overlap_words=40):
    """
    Topic-aware chunking:
    1. Split by headings (chapters, definitions, theorems, etc.)
    2. Within each section → do sentence-based chunking
    3. Control chunk size: ~250 words + 40 word overlap
    """
    cleaned = clean_text(text)
    sections = split_by_headings(cleaned)

    final_chunks = []

    for section in sections:
        sentences = sent_tokenize(section)
        current_chunk = []
        current_word_count = 0

        for sent in sentences:
            words = sent.split()
            w = len(words)

            # If adding this sentence exceeds limit → save chunk
            if current_word_count + w > max_words:
                chunk = " ".join(current_chunk).strip()
                if chunk:
                    final_chunks.append(chunk)

                # apply overlap
                if overlap_words > 0:
                    overlapping = " ".join(" ".join(current_chunk).split()[-overlap_words:])
                    current_chunk = [overlapping]
                    current_word_count = len(overlapping.split())
                else:
                    current_chunk = []
                    current_word_count = 0

            current_chunk.append(sent)
            current_word_count += w

        # save remainder
        if current_chunk:
            final_chunks.append(" ".join(current_chunk).strip())

    # Final cleanup
    final_chunks = [c for c in final_chunks if len(c.split()) > 30]  # remove tiny chunks

    return final_chunks
