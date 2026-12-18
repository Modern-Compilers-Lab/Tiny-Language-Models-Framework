"""Reference tokens: a closed set of names that stand for local variables.

A reference token is a valid identifier that is one token of the tokenizer and means nothing
by itself. A model trained with them sees a variable as "the third variable of this function"
and not as a string of letters, so that an unfamiliar name can be replaced by a reference
token before the model reads the code and put back afterwards.

Three kinds of tokens are added:

  VREFk       the reference token, as it is written after a bracket or at the start of a line;
  " VREFk"    the same after a space. Words of a byte-level vocabulary carry the space before
              them (" count" is one token), so that without this form the space would be left
              as a token of its own, and that lone space would announce a reference token
              before the model has chosen to write one;
  OPEN CLOSE  brackets for the spelling of a variable where it first appears:
              VREF3 OPEN user_count CLOSE declares that VREF3 is called user_count. The
              spelling keeps what a name says about the variable; every later use is the
              reference token alone.
"""

COUNT = 256
PREFIX = "VREF"
NAMES = tuple("%s%d" % (PREFIX, i) for i in range(COUNT))
SPACED = tuple(" " + n for n in NAMES)
OPEN, CLOSE = "⟦", "⟧"


def tokenizer_with_slots(source, destination=None, spaced=True, spelling=True):
    """The tokenizer of `source` with the reference tokens added, saved if asked."""
    from tokenizers import AddedToken
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(source)
    new = [AddedToken(n, single_word=True, lstrip=False, rstrip=False, normalized=False) for n in NAMES]
    if spaced:
        # Not "single word": the character before the space is usually part of a word.
        new += [AddedToken(n, single_word=False, lstrip=False, rstrip=False, normalized=False) for n in SPACED]
    if spelling:
        new += [AddedToken(n, single_word=False, lstrip=False, rstrip=False, normalized=False) for n in (OPEN, CLOSE)]
    tok.add_tokens(new)
    if destination is not None:
        tok.save_pretrained(destination)
    return tok


def _single(tok, text, expected):
    """The id of the last token of `text` when it is exactly `expected`, else None."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return ids[-1] if ids and tok.decode(ids[-1:]) == expected else None


def slot_ids(tok):
    """Token ids of the reference tokens, or None when the tokenizer does not have them."""
    ids = []
    for name in NAMES:
        pieces = tok(name, add_special_tokens=False)["input_ids"]
        if len(pieces) != 1 or tok.decode(pieces) != name:
            return None
        ids.append(pieces[0])
    return ids


def spaced_ids(tok):
    """Token ids of the reference tokens after a space, or None when a reference token after
    a space is not one token that includes the space."""
    ids = [_single(tok, "x =" + name, name) for name in SPACED]
    return None if None in ids or len(set(ids)) != COUNT else ids


def spelling_ids(tok):
    """Token ids of the two brackets of a declared spelling, or None."""
    ids = [_single(tok, NAMES[0] + mark, mark) for mark in (OPEN, CLOSE)]
    return None if None in ids else ids


def first_new_id(tok):
    """The smallest id among the added tokens of this module, or None without them."""
    bare = slot_ids(tok)
    if bare is None:
        return None
    return min(bare + (spaced_ids(tok) or []) + (spelling_ids(tok) or []))


def declared(handle, spelling):
    """The text of a first appearance: the reference token and the spelling of the variable."""
    return handle + OPEN + spelling + CLOSE


def clean(code):
    """True when the code contains nothing that could be taken for a token of this module."""
    return PREFIX not in code and OPEN not in code and CLOSE not in code


def restore(text, table):
    """Put the names back: `table` gives the name of each reference token of the text that
    the model read. A reference token that the model declares itself takes the spelling it
    declares; an unknown one is left as it is."""
    import re

    table = dict(table)

    def declare(match):
        table[PREFIX + match.group(1)] = match.group(2)
        return match.group(2)

    number = re.escape(PREFIX) + r"(\d+)"
    text = re.sub(number + re.escape(OPEN) + "(.*?)" + re.escape(CLOSE), declare, text)
    return re.sub(number, lambda m: table.get(m.group(0), m.group(0)), text)


class SlotNames:
    """The reference tokens in order, restarted for every document. Has the interface of the
    library's FreshNames, so that the same renaming code can use it."""

    def __init__(self, count=COUNT):
        self.count, self.index = count, 0

    def reset(self):
        self.index = 0

    def next(self, u=None):
        name = NAMES[self.index % self.count]
        self.index += 1
        return name


def slot_mapping(ordered_names, start=0):
    """Reference tokens for the names of one function, in the given order; None when there
    are more names than reference tokens."""
    if start + len(ordered_names) > COUNT:
        return None
    return {name: NAMES[start + i] for i, name in enumerate(ordered_names)}
