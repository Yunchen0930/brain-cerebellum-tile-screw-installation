"""Keep vLLM 0.11 working with transformers 5.

transformers 5 removed PreTrainedTokenizerBase.all_special_tokens_extended.
vLLM 0.11 still reads it while caching the tokenizer. The remaining tokens
are the same list vLLM already caches as all_special_tokens.
"""

try:
    import transformers.tokenization_utils_base as _base
except Exception:
    _base = None

if _base is not None:
    _cls = _base.PreTrainedTokenizerBase
    if not hasattr(_cls, "all_special_tokens_extended"):
        _cls.all_special_tokens_extended = property(
            lambda self: self.all_special_tokens
        )

try:
    import transformers.processing_utils as _processing
except Exception:
    _processing = None

if _processing is not None:
    _orig_validate = _processing.ProcessorMixin.validate_inputs

    def _validate_inputs(self, images=None, text=None, videos=None, audio=None, **kwargs):
        # vLLM 0.11 profiles placeholder tokens before any image or video is
        # attached. transformers 5 rejects that text-only call.
        try:
            return _orig_validate(
                self, images=images, text=text, videos=videos, audio=audio, **kwargs
            )
        except ValueError as exc:
            message = str(exc)
            if "tokens in the text but no " in message:
                return None
            raise

    _processing.ProcessorMixin.validate_inputs = _validate_inputs
