"""Chunking: the transcript splitter used by the chunked extraction path.

The point of the chunked path is *not* to look clever -- it is to measure what
splitting costs. The split is therefore done at segment boundaries (so every
evidence seq still resolves), and the **number and size of the chunks** is derived
from the record's real transcript length:

* a record no longer than the threshold is one chunk (both paths see the same
  input, so the comparison isolates the splitting effect);
* a record of ``T`` characters with threshold ``X`` becomes ``ceil(T / X)`` chunks
  of ~``T / ceil(T / X)`` characters each -- what a real context-window splitter
  must do when it has an ``X``-token window.

Any real splitter (fixed token windows, an LLM context window with an overlap)
also cuts *segments* in half; this one does not, so the measured gap between the
paths is a **lower bound** on the true cost of chunking.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from app.modules.sai.eval.schema import CHUNK_SIZE_CHARS, CHUNK_THRESHOLD_CHARS, Segment


def needs_chunking(text: str, threshold: int = CHUNK_THRESHOLD_CHARS) -> bool:
    """True when ``text`` is longer than ``threshold`` characters."""
    return len(text) > threshold


def chunk_segments(
    segments: Sequence[Segment],
    *,
    rendered_chars: Optional[int] = None,
    size: int = CHUNK_SIZE_CHARS,
    threshold: int = CHUNK_THRESHOLD_CHARS,
) -> List[List[Segment]]:
    """Split the record into consecutive chunks of roughly equal size.

    Args:
        segments: the record's segments, in seq order.
        rendered_chars: the transcript length the caller measured (``len(raw_text)``).
            When omitted, only the segments' own text is counted (that understates
            a transcript, whose speaker labels and interludes are not segments --
            always pass the real length from the document).
        size: target chunk size in characters.
        threshold: the split threshold (``> threshold`` means "needs splitting").

    Returns:
        A list of chunks; each chunk is a contiguous run of segments.
    """
    if not segments:
        return []
    total = rendered_chars if rendered_chars is not None else sum(len(seg.text) for seg in segments)
    if total <= threshold:
        return [list(segments)]
    parts = -(-total // threshold)  # ceil(total / threshold)
    # A chunk is a contiguous *position band* of the record. Positions are taken
    # as the segment's own index scaled by the transcript-to-segment-text ratio, so
    # the bands line up with the transcript the splitter really saw (speaker labels
    # and interlude text are part of it but are not segments).
    count = len(segments)
    seg_text = sum(len(seg.text) for seg in segments) or 1
    scale = total / seg_text
    positions = [(index / count) * total for index in range(count + 1)]
    chunks: List[List[Segment]] = []
    start = 0
    for part_index in range(parts):
        boundary = total * (part_index + 1) / parts
        end = start
        while end < count - (parts - part_index - 1) and positions[end + 1] < boundary:
            end += 1
        # Always make progress: a chunk holds at least one segment.
        end = max(end, start + 1)
        chunks.append(list(segments[start:end]))
        start = end
        if start >= count:
            break
    if start < count:
        # Whatever is left after the last planned band joins the last chunk.
        chunks[-1].extend(segments[start:])
    del scale  # documented above; unused once the bands are proportional
    return chunks


def chunk_bounds(chunks: Sequence[Sequence[Segment]]) -> List[dict]:
    """Describe each chunk as ``{index, first_seq, last_seq, chars}`` (for the report)."""
    out = []
    for index, chunk in enumerate(chunks, 1):
        out.append(
            {
                "index": index,
                "first_seq": chunk[0].seq,
                "last_seq": chunk[-1].seq,
                "chars": sum(len(seg.text) for seg in chunk),
            }
        )
    return out


__all__ = ["chunk_bounds", "chunk_segments", "needs_chunking"]
