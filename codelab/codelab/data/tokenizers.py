"""Tokenizers: the TinyPy character tokenizer (two versions) and a loader for Hugging Face ones.

TinyPy text (programs and their traces) is cut into 52 tokens: the letters a-z, the digits,
the symbols of the language and of the trace format, and three longer tokens: "\\n#STEP\\n",
"\\n\\n" and "if". Spaces are dropped (they carry no information in TinyPy).

    tok = tinypy(version=2)
    ids = tok.encode("x = 5\\nif x < 9:\\n\\ty = x + 1")
    tok.decode(ids)          # 'x=5\\nifx<9:\\n\\ty=x+1'  (spaces are not kept)

version=1  research_question_2/data_generation/tinypy_code_tracer_tokenizer.py (the original,
           used for every RQ2 model). "if" also matches inside a name: 'mifz' -> m|if|z.
version=2  dry_framework_new/common/tinypy_tokenizer.py (Aziz's correction): "if" is a token
           only as a whole word (regex \\bif\\b), so 'mifz' -> m|i|f|z. Same 52 ids.

Both are checked id for id against the originals in tests/test_tokenizers.py.
"""
import re

# The vocabulary in the originals' order. Ids are positions after a stable sort by length,
# longest first: '\n#STEP\n'=0, '\n\n'=1, 'if'=2, ';'=3, ... '>'=51.
_TINYPY_TOKENS = [
    ';', '?', '@', '^', '$',
    '\n#STEP\n',
    '\n', '\t', '\n\n',
    'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm',
    'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z',
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    '=', '+', '-',
    ':',
    'if', '<', '>',
]
TINYPY_VOCAB = sorted(_TINYPY_TOKENS, key=len, reverse=True)


class TinyPyTokenizer:
    """The TinyPy character tokenizer. See the module docstring for the two versions.

        tok = TinyPyTokenizer(version=1)
        tok.tokenize("mifz = 1")     # ['m', 'if', 'z', '=', '1']
        tok.vocab_size               # 52
    """

    def __init__(self, version=2):
        if version not in (1, 2):
            raise ValueError("version is 1 (original) or 2 (whole-word 'if')")
        self.version = version
        self.vocab = list(TINYPY_VOCAB)
        if version == 1:
            alternatives = [re.escape(t) for t in self.vocab]
        else:
            alternatives = [r'\bif\b'] + [re.escape(t) for t in self.vocab if t != 'if']
        # Any other single non-space character is a token too; it has no id, so encoding it
        # raises a KeyError, exactly as in the originals.
        self.pattern = "|".join(alternatives) + '|[^ ]+?'
        self.regex = re.compile(self.pattern)
        self.ids = {t: i for i, t in enumerate(self.vocab)}

    @property
    def vocab_size(self):
        return len(self.vocab)

    def tokenize(self, text):
        """The token strings of a text: tokenize('x=1') -> ['x', '=', '1']."""
        return self.regex.findall(text)

    def encode(self, text):
        """Token ids of a text; raises KeyError on a character outside the vocabulary.

            tinypy().encode("x=1")   # [33, 46, 37]
        """
        return [self.ids[t] for t in self.tokenize(text)]

    def decode(self, ids):
        """The text of a list of ids (without the spaces, which encode drops).

            tok.decode(tok.encode("x = 1"))   # 'x=1'
        """
        return "".join(self.vocab[i] for i in ids)

    def to_hf(self):
        """The same tokenizer as a transformers.PreTrainedTokenizerFast (ids identical).

        Built from the `tokenizers` library: spaces are removed, then the same regex cuts each
        piece, and a WordLevel model maps pieces to ids. There is no unknown token: as in the
        original, a character outside the vocabulary is an error.

            hf_tok = tinypy(2).to_hf()
            hf_tok("x=1")["input_ids"]    # [33, 46, 37]
        """
        from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        core = Tokenizer(models.WordLevel(vocab=dict(self.ids), unk_token=None))
        core.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(" ", behavior="removed"),
            pre_tokenizers.Split(Regex(self.pattern), behavior="isolated"),
        ])
        core.decoder = decoders.Fuse()
        return PreTrainedTokenizerFast(tokenizer_object=core, clean_up_tokenization_spaces=False)


def tinypy(version=2):
    """The TinyPy tokenizer: version 1 (original) or 2 (Aziz's whole-word 'if').

        tok = tinypy(2)
        tok.encode("a=1")
    """
    return TinyPyTokenizer(version)


def hf(name_or_path, **kwargs):
    """A Hugging Face tokenizer by hub name or local folder (AutoTokenizer.from_pretrained).

        tok = hf("bigcode/starcoder2-3b")
        tok = hf("/path/to/my_tokenizer", local_files_only=True)
    """
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name_or_path, **kwargs)
