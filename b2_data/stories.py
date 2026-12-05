"""Streaming reader for TinyStories-style plain-text corpora.

TinyStoriesV2-GPT4 stores one story after another, separated by the literal
``<|endoftext|>`` marker.  Reading the 2.2 GB training file into a Python
string is not practical, so :func:`iter_stories` streams it in chunks and
only keeps one story in memory at a time.

The reader also accepts files that use blank lines between stories.  That
fallback is intended for small fixtures/tests; the canonical TinyStories
files use ``<|endoftext|>``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator, Union

STORY_SEPARATOR = "<|endoftext|>"

# A blank line (one or more empty lines) separates paragraphs in the fallback.
_BLANK_LINE_RE = re.compile(r"\n[ \t]*\n\s*")

PathLike = Union[str, Path]


def iter_stories(
    path: PathLike,
    separator: str = STORY_SEPARATOR,
    chunk_size: int = 1 << 20,
) -> Iterator[str]:
    """Yield non-empty stories from *path*.

    Parameters
    ----------
    path:
        UTF-8 text file.
    separator:
        Document separator.  Defaults to TinyStories' ``<|endoftext|>``.
    chunk_size:
        Number of characters read per I/O call.  A separator split across two
        chunks is handled correctly because the unfinished tail is retained.

    Notes
    -----
    Every yielded story has leading/trailing whitespace removed.  Empty
    documents (for example the empty segment before a leading separator) are
    skipped.

    If no ``separator`` occurs anywhere in the file, the whole file is treated
    as one story, except that blank-line-separated blocks are used as a
    fallback.  This makes small hand-written fixtures convenient without
    changing the canonical TinyStories behavior.
    """
    if not separator:
        raise ValueError("separator must be a non-empty string")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    path = Path(path)
    buffer = ""
    saw_separator = False

    # utf-8-sig transparently removes a UTF-8 BOM if one is present.
    # Universal-newline mode normalizes CRLF/CR to "\n" on every platform.
    with path.open("r", encoding="utf-8-sig", newline=None) as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            buffer += chunk

            search_from = 0
            while True:
                index = buffer.find(separator, search_from)
                if index < 0:
                    break
                saw_separator = True
                story = buffer[search_from:index].strip()
                if story:
                    yield story
                search_from = index + len(separator)
            buffer = buffer[search_from:]

        # The last separator may be at the very end of the file.  Anything
        # before it was already yielded; anything after it is a final story.
        tail = buffer.strip()
        if tail:
            if saw_separator:
                yield tail
            else:
                # No <|endoftext|> at all: support blank-line fixtures.
                for block in _BLANK_LINE_RE.split(tail):
                    block = block.strip()
                    if block:
                        yield block
