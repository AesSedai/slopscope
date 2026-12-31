"""Chat compilation, span alignment and activation capture."""

from .corpus import compile_corpus_jsonl, normalize_record, split_sentences_with_spans
from .extractor import ActivationShardWriter, extract_activations
from .spans import ResolvedRecord, map_char_spans_to_token_spans, resolve_record_spans

__all__ = [
    "ActivationShardWriter",
    "ResolvedRecord",
    "compile_corpus_jsonl",
    "extract_activations",
    "map_char_spans_to_token_spans",
    "normalize_record",
    "resolve_record_spans",
    "split_sentences_with_spans",
]
