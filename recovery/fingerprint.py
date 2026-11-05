"""Find the model file that made a slot: shape from the headers, then layer-0 K and V values.

1. Shape: the slot's layer count, K and V width per layer, and token-ID range must fit the GGUF
   header. This needs no tensor data and rules out other model families.
2. Values: for each file that fits, layer-0 K and V are recomputed for the slot's cells (tokens
   from `tokens[]`, or each cell's nearest V row when the slot has none) and compared with the
   stored rows. The exact file sits at the cache's noise floor. Another file of the same model
   sits at a few percent.

Thresholds and the evidence behind them are in recovery/README.md.
"""

import enum
import hashlib
import mmap
import os
from dataclasses import asdict, dataclass, replace

import gguf
import numpy as np
from parse_state import GGSQ, R, parse, unpack_server_tokens
from tt_common import Model, sha256_file

from recovery import REPO
from recovery.engine_table import act_quantiser, load, rms_norm_engine, to_cache
from recovery.verdicts import NOISE_REL, nearest_tokens

SAME_MODEL_MAX = 0.10  # median gap; the largest same-model median measured is 6.9% (Q2_K)
NEAREST_SAMPLE = 512  # cells matched by nearest V row when the slot stores no tokens
TABLES_DIR = os.path.join(REPO, "work", "engine_tables")
# Every tensor layer-0 K and V depend on: files equal in these give the same tables.
LAYER0 = (
    "token_embd.weight",
    "blk.0.attn_norm.weight",
    "blk.0.attn_v.weight",
    "blk.0.attn_k.weight",
    "blk.0.attn_k_norm.weight",
)


class Match(enum.StrEnum):
    """How well one model file fits a slot, best first."""

    EXACT = "exact_file"  # layer-0 K and V at the noise floor
    SAME_MODEL = "same_model"  # shape fits, values within SAME_MODEL_MAX
    NOT_CHECKED = "not_checked"  # shape fits, but the values could not be recomputed
    NO_MATCH = "no_match"


RANK = {m: i for i, m in enumerate(Match)}


class NoModelMatch(Exception):
    """No candidate file may be used for this slot under the matching policy."""


@dataclass(frozen=True)
class SlotShape:
    """What a slot file's header says about the model that wrote it."""

    n_layer: int
    k_width: tuple[int, ...]  # elements per cell, per layer
    v_width: tuple[int, ...]
    k_type: str  # layer 0
    v_type: str
    n_rot_k: int  # Hadamard block size, 0 if none
    n_rot_v: int
    n_cells: int
    n_tokens: int  # entries in tokens[]
    max_token: int  # -1 when tokens[] is empty

    def cache(self) -> str:
        """Return the cache type in words, e.g. 'Q8_0 + Hadamard 64'."""
        rot = f" + Hadamard {self.n_rot_v}" if self.n_rot_v else ""
        return f"{self.v_type}{rot}"


@dataclass(frozen=True)
class ModelShape:
    """What a GGUF header says about the KV cache its model writes."""

    arch: str
    name: str
    n_layer: int
    k_width: tuple[int, ...]
    v_width: tuple[int, ...]
    n_vocab: int
    layer0_types: dict[str, str]


@dataclass(frozen=True)
class Gap:
    """Per-cell relative gap |stored - recomputed| / |stored|."""

    p50: float
    p99: float
    max: float

    @classmethod
    def of(cls, gap: np.ndarray) -> "Gap":
        """Summarise per-cell gaps."""
        return cls(*(float(x) for x in np.percentile(gap, [50, 99, 100])))


@dataclass
class Candidate:
    """One model file's fit to the slot."""

    path: str
    match: Match
    reason: str = ""  # why it is no_match or not_checked
    shape: ModelShape | None = None
    v_gap: Gap | None = None
    k_gap: Gap | None = None
    cells: int = 0  # cells compared
    tokens_from: str = ""  # "tokens[]" or "nearest V row"
    layer0_digest: str = ""  # SHA-256 over the LAYER0 tensors, for exact matches

    def score(self) -> float:
        """Return the larger median gap, or infinity when the values were not compared."""
        return max(self.v_gap.p50, self.k_gap.p50) if self.v_gap and self.k_gap else np.inf


@dataclass
class Fingerprint:
    """A slot's shape and every candidate file, best match first."""

    slot: str
    shape: SlotShape
    candidates: list[Candidate]

    def to_dict(self) -> dict:
        """Return the fingerprint as JSON-ready data."""
        return asdict(self)


@dataclass(frozen=True)
class Selection:
    """The model file to recover with, and what the examiner must be told about it."""

    path: str
    match: Match
    tied: tuple[str, ...] = ()  # other files that layer 0 cannot tell apart from path
    warning: str = ""


class Registry:
    """Candidate model files, each opened once and reused across slots."""

    def __init__(self, paths: list[str]):
        """Register the GGUF files at paths; nothing is read until a slot needs them."""
        self.paths = list(paths)
        self._open: dict[str, tuple[Model | str, ModelShape | None]] = {}
        self._digest: dict[str, str] = {}

    def get(self, path: str) -> tuple[Model | str, ModelShape | None]:
        """Return (Model, or why it cannot be used) and the header shape (None if unreadable)."""
        if path not in self._open:
            try:
                m = Model(path)
                self._open[path] = m, model_shape(m.r)
            except (ValueError, NotImplementedError) as e:  # PoC maths: plain qwen3 only
                try:
                    self._open[path] = str(e), model_shape(gguf.GGUFReader(path))
                except Exception as e2:  # a truncated or non-GGUF file must not stop the others
                    self._open[path] = f"unreadable GGUF: {e2}", None
        return self._open[path]

    def digest(self, path: str) -> str:
        """Return the layer-0 digest of a file that opened as a Model."""
        if path not in self._digest:
            self._digest[path] = layer0_digest(self.get(path)[0])
        return self._digest[path]


def fingerprint(
    slot: str,
    models: "Registry | list[str]",
    tables_dir: str = TABLES_DIR,
    use_tokens: bool = True,
) -> Fingerprint:
    """Compare a slot file with each model file, and rank the files.

    With use_tokens False, tokens[] is ignored (it may have been edited) and each cell's token is
    its nearest V row instead, which builds and caches every fitting file's V table.
    """
    reg = models if isinstance(models, Registry) else Registry(models)
    shape = slot_shape(slot)
    checked = shape if use_tokens else replace(shape, max_token=-1)
    state = None
    out = []
    for path in reg.paths:
        m, ms = reg.get(path)
        reasons = shape_mismatch(checked, ms) if ms else [str(m)]
        if reasons:
            out.append(Candidate(path, Match.NO_MATCH, "; ".join(reasons), ms))
            continue
        if isinstance(m, str):
            out.append(Candidate(path, Match.NOT_CHECKED, m, ms))
            continue
        if state is None:
            state = parse(slot, want_layers=(0,))
            if not use_tokens:
                state["tokens"] = state["tokens"][:0]
        try:
            v, k, source = layer0_gaps(m, state, tables_dir)
        except ValueError as e:  # a cache type with no recomputation
            out.append(Candidate(path, Match.NOT_CHECKED, str(e), ms))
            continue
        c = Candidate(path, classify(Gap.of(v), Gap.of(k), shape), "", ms, Gap.of(v), Gap.of(k))
        c.cells, c.tokens_from = len(v), source
        if c.match == Match.EXACT:
            c.layer0_digest = reg.digest(path)
        out.append(c)
    out.sort(key=lambda c: (RANK[c.match], c.score(), c.path))
    return Fingerprint(slot, shape, out)


def classify(v: Gap, k: Gap, shape: SlotShape) -> Match:
    """Label a file whose shape fits from its median K and V gaps."""
    if v.p50 <= NOISE_REL[shape.v_type] and k.p50 <= NOISE_REL[shape.k_type]:
        return Match.EXACT
    if max(v.p50, k.p50) <= SAME_MODEL_MAX:
        return Match.SAME_MODEL
    return Match.NO_MATCH


def select(fp: Fingerprint, allow_same_model: bool = False) -> Selection:
    """Choose the file to recover with: the exact file, else a same-model file if allowed.

    Raises NoModelMatch when no file may be used.
    """
    exact = [c for c in fp.candidates if c.match == Match.EXACT]
    if exact:
        if len({c.layer0_digest for c in exact}) > 1:
            names = ", ".join(_name(c.path) for c in exact)
            raise NoModelMatch(f"{names} all match at the noise floor but differ in layer 0")
        tied = tuple(c.path for c in exact[1:])
        warning = ""
        if tied:
            names = ", ".join(_name(p) for p in (exact[0].path, *tied))
            warning = f"TIE: layer 0 cannot tell {names} apart; their tables are identical"
        return Selection(exact[0].path, Match.EXACT, tied, warning)
    same = [c for c in fp.candidates if c.match == Match.SAME_MODEL]
    if same:
        c = same[0]
        msg = (
            f"no exact file; nearest is {_name(c.path)}, another file of the same model "
            f"(median gap V {c.v_gap.p50:.1%}, K {c.k_gap.p50:.1%}). Near-match recovery was "
            "tested on 3 layer-0 inputs from one publisher only"
        )
        if not allow_same_model:
            raise NoModelMatch(f"{msg}. Pass --allow-same-model to use it.")
        return Selection(c.path, Match.SAME_MODEL, (), f"WARNING: {msg}.")
    why = "; ".join(f"{_name(c.path)}: {c.reason or c.match}" for c in fp.candidates)
    raise NoModelMatch(f"no file matches this slot ({why or 'no candidates'})")


def shape_mismatch(slot: SlotShape, m: ModelShape) -> list[str]:
    """Return why a model cannot have written this slot (empty if its shape fits)."""
    out = []
    if slot.n_layer != m.n_layer:
        out.append(f"{m.n_layer} layers, slot has {slot.n_layer}")
    else:
        for kind, s, w in (("K", slot.k_width, m.k_width), ("V", slot.v_width, m.v_width)):
            bad = [i for i, (a, b) in enumerate(zip(s, w, strict=True)) if a != b]
            if bad:
                i = bad[0]
                out.append(f"{kind} width {w[i]} at layer {i}, slot has {s[i]}")
    if slot.max_token >= m.n_vocab:
        out.append(f"vocabulary {m.n_vocab}, slot has token {slot.max_token}")
    return out


def slot_shape(path: str) -> SlotShape:
    """Read a slot file's header and tokens[] without decoding the cache."""
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as b:
        r = R(b)
        if r.u32() != GGSQ:
            raise ValueError(f"{path} is not a ggsq state file")
        if (ver := r.u32()) != 4:
            raise ValueError(f"state version {ver}, parser written for 4")
        tokens = unpack_server_tokens(np.frombuffer(r.raw(4 * r.u32()), np.int32))["ids"]
        for _ in range(r.u32()):  # streams; the first with cells is used, as in recovery.slots
            if cells := r.u32():
                break
        else:
            raise ValueError(f"{path} holds no KV cells")
        for _ in range(cells):
            r.o += 4  # pos
            n_seq = r.u32()
            r.o += 4 * n_seq
        v_trans, n_layer, n_rot_k, n_rot_v = (r.u32() for _ in range(4))
        k_types, k_width = _rows(r, n_layer, cells, transposed=False)
        v_types, v_width = _rows(r, n_layer, cells, transposed=bool(v_trans))
        if r.o > len(b):
            raise ValueError(f"{path} is truncated")
    known = tokens[tokens >= 0]
    return SlotShape(
        n_layer,
        k_width,
        v_width,
        k_types[0],
        v_types[0],
        n_rot_k,
        n_rot_v,
        cells,
        len(tokens),
        int(known.max()) if len(known) else -1,
    )


def model_shape(reader: gguf.GGUFReader) -> ModelShape:
    """Read the KV cache shape a GGUF's model writes from its header."""
    f = reader.fields

    def get(key, default=None):
        return f[key].contents() if key in f else default

    arch = get("general.architecture")
    n_layer = int(get(f"{arch}.block_count"))
    n_embd, n_head = int(get(f"{arch}.embedding_length")), get(f"{arch}.attention.head_count")
    n_head = n_head if isinstance(n_head, list) else [n_head] * n_layer
    n_kv = get(f"{arch}.attention.head_count_kv", n_head)
    n_kv = n_kv if isinstance(n_kv, list) else [n_kv] * n_layer
    k_len = int(get(f"{arch}.attention.key_length", n_embd // n_head[0]))
    v_len = int(get(f"{arch}.attention.value_length", n_embd // n_head[0]))
    tensors = {t.name: t.tensor_type.name for t in reader.tensors}
    return ModelShape(
        arch,
        get("general.name", ""),
        n_layer,
        tuple(int(h) * k_len for h in n_kv),
        tuple(int(h) * v_len for h in n_kv),
        len(f["tokenizer.ggml.tokens"].data),
        {name: tensors[name] for name in LAYER0 if name in tensors},
    )


def layer0_gaps(
    m: Model, st: dict, tables_dir: str = TABLES_DIR
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return the per-cell K and V gaps of a parsed slot against model m, and the token source."""
    s = next(x for x in st["streams"] if x["cell_count"])
    pos, tokens = s["pos"], st["tokens"]
    known = pos < len(tokens)
    known[known] = tokens[pos[known]] >= 0
    if known.any():
        cells, ids, source = np.flatnonzero(known), tokens[pos[known]], "tokens[]"
    else:
        cells = np.unique(np.linspace(0, len(pos) - 1, NEAREST_SAMPLE).astype(np.int64))
        sha = sha256_file(m.path)
        table = load(m, tables_path(sha, tables_dir), sha).for_cache(s["v_type"], s["n_rot_v"])
        ids, source = nearest_tokens(table, s["V"][0][cells])[0], "nearest V row"
    v, k = simulate_kv(m, ids, pos[cells])
    v = to_cache(v, s["v_type"], s["n_rot_v"])
    k = to_cache(k, s["k_type"], s["n_rot_k"])
    return rel_gap(s["V"][0][cells], v), rel_gap(s["K"][0][cells], k), source


def simulate_kv(m: Model, ids: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return layer-0 V and K for tokens at positions, as ggml-cpu computes them before caching.

    V = W_v @ q(h); K = RoPE_neox(RMSNorm_head(W_k @ q(h)) * k_norm, pos), where q is the
    activation round trip of each weight's type (qwen3 graph, llama.cpp src/models/qwen3.cpp).
    """
    h = rms_norm_engine(
        m.weight("token_embd.weight", ids), m.weight("blk.0.attn_norm.weight").reshape(-1), m.eps
    )
    out = []
    for name in ("blk.0.attn_v.weight", "blk.0.attn_k.weight"):
        q = act_quantiser(m.tensors[name].tensor_type.name)
        out.append(q(h).astype(np.float64) @ m.weight(name).astype(np.float64).T)
    v, k = (x.astype(np.float32) for x in out)
    k = k.reshape(len(ids), m.n_head_kv, m.head_dim)
    k = rms_norm_engine(k, m.weight("blk.0.attn_k_norm.weight").reshape(-1), m.eps)
    return v, rope_neox(k, pos, m.rope_base).reshape(len(ids), -1)


def rope_neox(k: np.ndarray, pos: np.ndarray, base: float) -> np.ndarray:
    """Rotate (cells, heads, dim) with NEOX RoPE, angles built as ggml-cpu builds them.

    ggml_rope_cache_init multiplies theta by base^(-2/dim) in float32 once per pair, so the
    rounding grows with the pair index; float64 angles would miss the stored K by up to 1e-3.
    """
    half = k.shape[-1] // 2
    scale = np.float32(np.power(np.float32(base), np.float32(-2.0) / np.float32(k.shape[-1])))
    theta = pos.astype(np.float32)
    cos, sin = np.empty((len(pos), half), np.float32), np.empty((len(pos), half), np.float32)
    for i in range(half):
        t = theta.astype(np.float64)  # cosf and sinf: rounded to float32 once
        cos[:, i], sin[:, i] = np.cos(t), np.sin(t)
        theta = theta * scale
    c, s = cos[:, None, :], sin[:, None, :]
    x0, x1 = k[..., :half], k[..., half:]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], -1)


def rel_gap(stored: np.ndarray, recomputed: np.ndarray) -> np.ndarray:
    """Return |stored - recomputed| / |stored| per row (0 for a zero row that matches)."""
    num = np.linalg.norm(stored - recomputed, axis=1)
    den = np.linalg.norm(stored, axis=1)
    return np.divide(num, den, out=np.where(num > 0, np.inf, 0.0), where=den > 0)


def layer0_digest(m: Model) -> str:
    """Return a SHA-256 over the types and bytes of the tensors layer-0 K and V depend on."""
    h = hashlib.sha256()
    for name in LAYER0:
        t = m.tensors[name]
        h.update(f"{name}:{t.tensor_type.name}:".encode())
        h.update(np.ascontiguousarray(t.data).data)
    return h.hexdigest()


def tables_path(model_sha256: str, tables_dir: str = TABLES_DIR) -> str:
    """Return where the V table of the model with this SHA-256 is cached."""
    return os.path.join(tables_dir, f"{model_sha256[:16]}.npz")


def model_files(path: str) -> list[str]:
    """Return a GGUF path as a list, or every GGUF in a folder."""
    if os.path.isdir(path):
        names = sorted(n for n in os.listdir(path) if n.lower().endswith(".gguf"))
        return [os.path.join(path, n) for n in names]
    return [path]


def describe(fp: Fingerprint) -> list[str]:
    """Return the fingerprint as text lines, best match first."""
    s = fp.shape
    lines = [
        f"slot: {s.n_layer} layers, K/V width {s.k_width[0]}/{s.v_width[0]}, "
        f"cache {s.cache()}, {s.n_cells} cells, tokens[] {s.n_tokens} (max id {s.max_token})"
    ]
    for c in fp.candidates:
        if c.v_gap and c.k_gap:
            detail = (
                f"median gap V {c.v_gap.p50:.1e} K {c.k_gap.p50:.1e} "
                f"({c.cells} cells, tokens from {c.tokens_from})"
            )
        else:
            detail = c.reason
        lines.append(f"  {c.match:<12} {_name(c.path):<40} {detail}")
    return lines


def _rows(r: R, n_layer: int, cells: int, transposed: bool) -> tuple[list[str], tuple[int, ...]]:
    """Skip one tensor per layer, returning each layer's type and elements per cell."""
    types, widths = [], []
    for _ in range(n_layer):
        t = gguf.GGMLQuantizationType(r.i32())
        if transposed:
            el, width = r.u32(), r.u32()
            r.o += el * width * cells
        else:
            row = r.u64()
            block, size = gguf.GGML_QUANT_SIZES[t]
            width = row // size * block
            r.o += row * cells
        types.append(t.name)
        widths.append(width)
    return types, tuple(widths)


def _name(path: str) -> str:
    return os.path.basename(path)
