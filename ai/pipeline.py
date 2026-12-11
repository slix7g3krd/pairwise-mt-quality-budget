"""Pairwise MT quality pipeline.

Probe contract (see ``README.md`` "业务到探针的映射" and ``bench/probe.py``):
a record is encoded as ``{"values": [int, ...]}`` (10 elements, 0-95) and the
quality verdict is a class label in ``0..7``, computed from the deterministic
bucket rule ``sum(values) % 8``.

The implementation is deliberately allocation-light: each call builds a fresh,
flat list of one-key dicts (so callers can freely mutate results without
corrupting shared state) and keeps no module-level cache, which keeps peak
memory flat across repeated runs. ``prepare`` is a no-op because the rule
needs no training/lookup state; ``reset`` only drops any residual state.
"""

LABELS = 8

_VALUES = "values"
_LABEL = "label"


def prepare(items):
    """Accept a batch of payloads.

    The classifier is stateless, so there is nothing to warm up. The items are
    only inspected for structural problems (and never mutated).
    """
    for item in items:
        if not isinstance(item, dict) or _VALUES not in item:
            raise ValueError("each item must be a dict with a 'values' field")
    return None


def process(batch, options=None):
    """Return one ``{"label": int}`` verdict per payload, in input order."""
    total = LABELS
    if options:
        total = int(options.get("labels", LABELS))

    # Localise lookups: the hot loop is a comprehension that avoids Python-level
    # attribute and global lookups per record.
    _sum = sum

    if total == LABELS:
        return [{_LABEL: _sum(p[_VALUES]) % LABELS} for p in batch]
    # Generic path for a caller-supplied bucket count.
    return [{_LABEL: _sum(p[_VALUES]) % total} for p in batch]


def reset():
    """No persistent state exists; provided for API parity with the probe."""
    return None
