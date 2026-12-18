import re
import struct
from tqdm import tqdm


class TinypyTokenizer():
    def __init__(self):
        # defining the keywords list
        self.keywords = sorted([
            # ' ',
            ';', '?', '@', '^', '$',
            '\n#STEP\n',
            '\n', '\t', '\n\n',
            'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm',
            'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z',
            '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
            '=', '+', '-',
            ':',
            'if', '<', '>',
        ], key=len, reverse=True)
        # creating the tokenizing regex
        #
        # 'if' is the only multi-character token made of letters, so it is the
        # only one that can ever match INSIDE a variable name: without a guard,
        # 'mifz' tokenizes as m|if|z (3 tokens) while 'mabz' gives m|a|b|z (4).
        # That makes token counts depend on which names were drawn. Requiring
        # word boundaries fixes it: '\bif\b' matches the keyword (bounded by
        # whitespace) but never a substring of a name. No capture group is used,
        # so findall still returns whole matches.
        alternatives = [r'\bif\b'] + [re.escape(kw) for kw in self.keywords
                                      if kw != 'if']
        pattern = "|".join(alternatives) + '|[^ ]+?'
        self.regex = re.compile(pattern)
        # creating the encoding_map and decoding_map
        self.encod_map = {kw: i for i, kw in enumerate(self.keywords)}
        self.decod_map = {i: kw for i, kw in enumerate(self.keywords)}

        # ---------------- additions ----------------
        self.vocab_size = len(self.keywords)
        if self.vocab_size > 256:
            raise ValueError(
                f"vocab is {self.vocab_size} > 256; uint8 .bin output no longer valid"
            )
        # Flat lookup table indexed by token string -> id, used by the fast path.
        # bytes(list_of_ids) is ~20x faster than struct.pack per token.
        self._get = self.encod_map.get

    def tokenize(self, input_string):
        return self.regex.findall(input_string)

    def encode(self, input_string):
        tokens = self.tokenize(input_string)
        return [self.encod_map[token] for token in tokens]

    def encode_tokens_list(self, tokens_list):
        return [self.encod_map[token] for token in tokens_list]

    def encode_test(self, input_string):
        tokens = self.tokenize(input_string)
        try:
            for token in tokens:
                self.encod_map[token]
        except Exception:
            print(f'{token}')
            return -1
        return 0

    def decode(self, tokens_ids):
        return [self.decod_map[id] for id in tokens_ids]

    # ================================================================
    # Additions used by the sharded corpus tokenizer
    # ================================================================
    def unknown_tokens(self, input_string):
        """Return the set of tokens in this string that have no id.
        Use this to diagnose an UnknownTokenError."""
        return {t for t in self.tokenize(input_string) if t not in self.encod_map}

    def encode_bytes(self, input_string):
        """Encode one string to raw uint8 bytes. Fast path: no struct, one
        allocation. Raises UnknownTokenError naming the offending token."""
        get = self._get
        ids = [get(t, -1) for t in self.regex.findall(input_string)]
        if -1 in ids:
            bad = next(t for t in self.regex.findall(input_string)
                       if t not in self.encod_map)
            raise UnknownTokenError(bad, input_string)
        return bytes(ids)

    def encode_snippets(self, snippets, separator='\n\n'):
        """Encode a list of snippets into one bytes blob, re-appending the
        separator after each so snippet boundaries survive in the token stream.
        Returns (blob, n_tokens)."""
        get = self._get
        findall = self.regex.findall
        out = bytearray()
        for snip in snippets:
            ids = [get(t, -1) for t in findall(snip + separator)]
            if -1 in ids:
                bad = next(t for t in findall(snip + separator)
                           if t not in self.encod_map)
                raise UnknownTokenError(bad, snip)
            out.extend(ids)
        return bytes(out), len(out)

    def decode_string(self, tokens_ids):
        """Inverse of encode_bytes: ids -> the original text minus spaces."""
        return ''.join(self.decod_map[i] for i in tokens_ids)

    def encode_to_file(self, input_file_path: str, output_file_path: str):
        print('loading', input_file_path, '...')
        with open(input_file_path, 'r') as f:
            examples_string = f.read()
        print('splitting the examples ...')
        # We remove the last element of the list because it is an empty string
        examples = examples_string.split('\n\n')[:-1]
        output_file = open(output_file_path, 'wb')
        for example in tqdm(examples):
            example = example + '\n\n'
            tokenized_example = self.tokenize(example)
            try:
                for token in tokenized_example:
                    token_id = self.encod_map[token]
                    output_file.write(struct.pack('B', token_id))
            except Exception:
                output_file.close()
                return (f"error token:{token}")
        output_file.close()
        return None


class UnknownTokenError(ValueError):
    def __init__(self, token, context=""):
        self.token = token
        self.context = context
        super().__init__(
            f"token {token!r} has no id. Context: {context[:200]!r}"
        )