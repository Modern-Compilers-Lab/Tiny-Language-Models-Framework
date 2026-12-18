"""Gate G-D2: the TinyPy tokenizers give the same ids as the originals.

The originals are imported from release_2026/ with importlib:
  v1  research_question_2/data_generation/tinypy_code_tracer_tokenizer.py
  v2  dry_framework_new/common/tinypy_tokenizer.py
The test texts are 2000 traced programs made by the original RQ2 generator (q = 0.8), plus
the same programs renamed with RQ2's reserved names, so many names contain the letters "if".
"""
import copy
import importlib.util
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codelab.data import names  # noqa: E402
from codelab.data import transforms as T  # noqa: E402
from codelab.data.tokenizers import TINYPY_VOCAB, hf, tinypy  # noqa: E402

RELEASE = Path(__file__).resolve().parents[2] / "release_2026"


def load(path, name):
    if not path.exists():
        pytest.skip(f"original not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def originals():
    v1 = load(RELEASE / "research_question_2/data_generation/tinypy_code_tracer_tokenizer.py",
              "orig_tok_v1")
    v2 = load(RELEASE / "dry_framework_new/common/tinypy_tokenizer.py", "orig_tok_v2")
    return {1: v1.TinypyTokenizer(), 2: v2.TinypyTokenizer()}


@pytest.fixture(scope="module")
def texts():
    """2000 traced TinyPy programs and their renamed copies, each ending with the '\\n\\n'
    separator as in encode_to_file."""
    gen_module = load(RELEASE / "research_question_2/data_generation/"
                      "tinypy_code_tracing_generator_parallel.py", "orig_rq2_gen_tok")
    gen_module.rarity = 0.8
    parallel = gen_module.ParallelTinyPyCodeTracingGenerator(10)
    gen = gen_module.TinyPyGenerator2(copy.deepcopy(parallel.arr), parallel.cte, 5, 1, 0)
    tracer = gen_module.TinyPyCodeTracer()
    random.seed(2024)
    out, policy = [], names.reserved(seed=1)
    while len(out) < 4000:
        code = gen.generate_code_snippet().strip("\n")
        full, error, _ = tracer.trace_snippet(code)
        if error is not None:
            continue
        out.append(full + "\n\n")
        renamed = T.rename(T.python_record(code, target=full[len(code) + 1:]), policy)
        out.append(renamed.code + "\n" + renamed.target + "\n\n")
    return out


def test_vocabulary_is_the_originals(originals):
    for version, original in originals.items():
        tok = tinypy(version)
        assert tok.vocab == original.keywords == TINYPY_VOCAB
        assert tok.ids == original.encod_map
        assert tok.vocab_size == 52


@pytest.mark.parametrize("version", [1, 2])
def test_ids_equal_originals(originals, texts, version):
    tok, original = tinypy(version), originals[version]
    for text in texts:
        assert tok.encode(text) == original.encode(text)


def test_versions_differ_only_on_if_inside_names(texts):
    v1, v2 = tinypy(1), tinypy(2)
    differ = [t for t in texts if v1.encode(t) != v2.encode(t)]
    assert differ                                      # the fixture contains such names
    for text in differ:
        words = {w for w in T.WORD.findall(text) if "if" in w and w != "if"}
        assert words


def test_decode_inverts_encode_up_to_spaces(texts):
    for version in (1, 2):
        tok = tinypy(version)
        for text in texts[:200]:
            assert tok.decode(tok.encode(text)) == text.replace(" ", "")


def test_unknown_character_is_an_error():
    with pytest.raises(KeyError):
        tinypy(2).encode("x = 1 * 2")


@pytest.mark.parametrize("version", [1, 2])
def test_hf_tokenizer_gives_the_same_ids(texts, version, tmp_path):
    pytest.importorskip("transformers")
    tok = tinypy(version)
    fast = tok.to_hf()
    batch = fast(texts, add_special_tokens=False)["input_ids"]
    assert batch == [tok.encode(t) for t in texts]
    assert fast.decode(batch[0]) == tok.decode(batch[0])
    fast.save_pretrained(tmp_path)                    # and back through the hf() loader
    again = hf(str(tmp_path), local_files_only=True)
    assert again(texts[:50], add_special_tokens=False)["input_ids"] == batch[:50]
