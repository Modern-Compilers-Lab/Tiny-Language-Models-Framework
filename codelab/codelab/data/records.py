"""Records, spans and datasets: the common currency of CodeLab.

A record is one piece of code plus labelled character ranges (spans):

    rec = Record(code="x = 5\\ny = x + 1\\n",
                 spans=[Span("variable", 0, 1, name="x", id=0, occurrence=0),
                        Span("variable", 6, 7, name="y", id=1, occurrence=0),
                        Span("variable", 10, 11, name="x", id=0, occurrence=1)],
                 meta={"source": "tinypy"})

Optional fields: `target` (text the model must produce after `code`, e.g. a trace or an output)
and `target_spans` (spans inside `target`). Transforms change `code` and keep every span
pointing at the right characters; `Record.replace` does the bookkeeping.

A Dataset is a list of records with a few helpers, saved as JSON lines (gzip).
"""
import gzip
import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Span:
    kind: str                 # "variable", "literal", "condition", "trace_step", ...
    start: int                # character offsets in the text, end exclusive
    end: int
    name: str = None          # the text's identity, e.g. the variable's current name
    id: int = None            # e.g. variable number inside the record (stable under renaming)
    occurrence: int = None    # e.g. 0 for the first occurrence of that variable
    extra: dict = field(default_factory=dict)

    def text(self, s):
        return s[self.start:self.end]


@dataclass
class Record:
    code: str
    spans: list = field(default_factory=list)
    target: str = None
    target_spans: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    # -------------------------------------------------------------- span helpers
    def spans_of(self, kind, in_target=False):
        return [s for s in (self.target_spans if in_target else self.spans) if s.kind == kind]

    def replace(self, edits, in_target=False):
        """Return a new record with character ranges replaced.

        edits: list of (start, end, new_text), non-overlapping. Spans that lie inside an edited
        range are resized to cover the new text exactly when the range equals the span; spans
        after an edit are shifted. A span that partly overlaps an edit is an error.
        """
        text = self.target if in_target else self.code
        spans = self.target_spans if in_target else self.spans
        edits = sorted(edits, key=lambda e: e[0])
        for (a0, a1, _), (b0, _b1, _) in zip(edits, edits[1:]):
            if b0 < a1:
                raise ValueError("overlapping edits")
        out, last = [], 0
        new_spans = []
        shifts = []  # (old_start, old_end, new_start, new_end)
        position = 0
        for start, end, new in edits:
            out.append(text[last:start])
            position += start - last
            shifts.append((start, end, position, position + len(new)))
            out.append(new)
            position += len(new)
            last = end
        out.append(text[last:])
        new_text = "".join(out)

        for s in spans:
            covered = None
            for old0, old1, new0, new1 in shifts:
                if s.start == old0 and s.end == old1:
                    covered = (new0, new1)
                    break
                if s.start < old1 and old0 < s.end and not (old0 >= s.start and old1 <= s.end):
                    raise ValueError(f"edit {old0}:{old1} partly overlaps span {s}")
            if covered:
                start, end = covered
            else:
                start = _shift(s.start, shifts, is_end=False)
                end = _shift(s.end, shifts, is_end=True)
            new_spans.append(Span(**{**asdict(s), "start": start, "end": end}))

        if in_target:
            return Record(self.code, list(self.spans), new_text, new_spans, dict(self.meta))
        return Record(new_text, new_spans, self.target, list(self.target_spans), dict(self.meta))

    # -------------------------------------------------------------- (de)serialisation
    def to_dict(self):
        d = {"code": self.code, "spans": [asdict(s) for s in self.spans], "meta": self.meta}
        if self.target is not None:
            d["target"] = self.target
            d["target_spans"] = [asdict(s) for s in self.target_spans]
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(code=d["code"], spans=[Span(**s) for s in d.get("spans", [])],
                   target=d.get("target"),
                   target_spans=[Span(**s) for s in d.get("target_spans", [])],
                   meta=d.get("meta", {}))


def _shift(offset, shifts, is_end):
    """New position of `offset` after edits; edits that start exactly at a span's start or end
    at its end belong to the span only when they cover it exactly (handled by the caller)."""
    delta = 0
    for old0, old1, new0, new1 in shifts:
        if old1 <= offset and not (old1 == offset and old0 == old1 and not is_end):
            delta = new1 - old1
        else:
            break
    return offset + delta


class Dataset:
    """A list of records, with helpers. Datasets are immutable: helpers return new datasets."""

    def __init__(self, records, name=None, meta=None):
        self.records = list(records)
        self.name = name
        self.meta = dict(meta or {})   # e.g. generator statistics; saved next to the records

    def __len__(self):
        return len(self.records)

    def __iter__(self):
        return iter(self.records)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return Dataset(self.records[i], self.name)
        return self.records[i]

    @property
    def store_key(self):
        """Content hash, so a dataset can be an argument of a @stored function."""
        h = hashlib.sha256()
        for r in self.records:
            h.update(json.dumps(r.to_dict(), sort_keys=True).encode())
        return h.hexdigest()[:16]

    def map(self, function):
        return Dataset([function(r) for r in self.records], self.name, self.meta)

    def filter(self, predicate):
        return Dataset([r for r in self.records if predicate(r)], self.name, self.meta)

    def sample(self, n, seed=0, stride=False):
        """n records at random (seeded), or with an even stride when stride=True (use stride for
        smoke tests on sorted files, where a prefix would be unrepresentative)."""
        if n >= len(self.records):
            return Dataset(self.records, self.name)
        if stride:
            step = len(self.records) / n
            return Dataset([self.records[int(i * step)] for i in range(n)], self.name)
        rng = random.Random(seed)
        return Dataset(rng.sample(self.records, n), self.name)

    def split(self, sizes, seed=0, key=None):
        """Split into parts of the given sizes (counts or fractions). With key=function(record),
        records sharing a key always land in the same part (e.g. the same program skeleton)."""
        groups = {}
        for i, r in enumerate(self.records):
            groups.setdefault(key(r) if key else i, []).append(r)
        order = list(groups)
        random.Random(seed).shuffle(order)
        total = len(self.records)
        counts = [int(round(s * total)) if isinstance(s, float) else s for s in sizes]
        parts, current, target = [], [], counts[0] if counts else total
        for g in order:
            if len(parts) < len(counts) - 1 and len(current) >= target:
                parts.append(Dataset(current, self.name))
                current, target = [], counts[len(parts)]
            current.extend(groups[g])
        parts.append(Dataset(current, self.name))
        return parts

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt") as f:
            for r in self.records:
                f.write(json.dumps(r.to_dict()) + "\n")
        if self.meta:
            path.with_name("meta.json").write_text(json.dumps(self.meta, indent=2, default=str))
        return path

    @classmethod
    def open(cls, path):
        path = Path(path)
        if path.is_dir():
            path = path / "records.jsonl.gz"
        with gzip.open(path, "rt") as f:
            records = [Record.from_dict(json.loads(line)) for line in f]
        meta_file = path.with_name("meta.json")
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        return cls(records, name=path.parent.name, meta=meta)
