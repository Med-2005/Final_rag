"""Stop words list used for query and text tokenization."""

from typing import Set

stop_words: Set[str] = {
    "a", "an", "the", "and", "or", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did",
    "how", "what", "which", "who", "when", "where", "why", "can",
    "could", "should", "would", "will", "i", "you",
}
