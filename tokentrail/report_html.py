"""Examiner report as one self-contained HTML file, for readers who do not know KV caches.

build() collects the case into a dict. render() turns it into HTML.

Slots are merged into conversations. A later save of a chat holds its earlier turns. So a slot
whose messages start another slot's messages belongs to the same conversation.
"""

import base64
import datetime as _dt
import hashlib
import html
import os
import re

from pathlib import Path

from tokentrail.case import Case, utc_now

LOGO = Path(__file__).resolve().parent / "assets" / "logo.png"

MARKER = re.compile(r"⟦(AMBIGUOUS|DUPLICATE) pos (\d+): ([^⟧]*)⟧")

LIMITS = [
    "Only what was still in the model's working memory (its context window) can be recovered. On long "
    "chats the engine drops the oldest messages, and those are gone from this evidence.",
    "The very last word of the last reply is usually missing: the engine writes it to the screen but "
    "never back into its memory.",
    "The model's private reasoning is only kept for the latest reply; the chat template removes it from "
    "earlier replies.",
    "Memory images: if the engine ran on a graphics card (GPU offload), its working memory was in GPU "
    "memory, which a normal RAM capture does not contain.",
    "Memory images: the words rebuilt from working memory are put in the order they sit in RAM. If the "
    "engine moved or reused parts of its memory during the chat, that order can be wrong.",
    "Rebuilding words from the model's working memory (method 2) and the model check work only for the Qwen3 "
    "architecture; for any other model only the stored word list (method 1) is read. Method 2 has been "
    "validated on Qwen3 4B and 8B "
    "(Q4_K_M) with llama.cpp b11793/b11889 slot files and Ollama/LM Studio process dumps. On raw RAM images "
    "it is limited unless the process memory is rebuilt first (#65).",
    "A file's last-access time is set by any read, including this tool's own acquisition and copies "
    "made before it; it is shown as \"last accessed\", not as user activity.",
    "Not checked yet: comparison with the chat application's own history to detect "
    "deleted chats, application-specific formats of Ollama and LM Studio, and recovery of deleted files "
    "from file-system records (deleted sessions are found in raw images by signature only).",
    "Method 2 reads F16 and q8_0 caches only. If the engine was set to another cache type (for example "
    "q4_0, an Ollama option), its working memory is not scanned: finding nothing does not mean there was "
    "no chat.",
    "Memory images: when one engine serves several chats at once from a shared cache (llama-server's "
    "default), method 2 can join two chats into one conversation, because RAM does not record which chat "
    "each cell belongs to (#105). Saved session files hold one chat each and are not affected.",
]

GLOSSARY = [  # (term, description), shown as the report's "Glossary terms" table
    ("Session (slot) file", "File in which llama.cpp saves a chat: tokens[] plus the KV cache for it."),
    ("Token / tokens[]", "A word or word piece. tokens[] is the list of token IDs at the start of a session file."),
    ("KV cache (working memory)", "Numbers the model computes for every token; a trace of the conversation."),
    ("Layer 0", "The model's first stage; its KV entries depend only on the word and its position."),
    ("E1", "Reads the token IDs (tokens[], or a word list found in RAM) and looks each up in the model's "
     "vocabulary. Exact, but reads an edited list as edited."),
    ("E2", "Ignores tokens[]; works out each word from layer 0 of the KV cache with a table computed from the "
     "model file. Works on damaged files and edited tokens[]."),
    ("E1 vs E2", "Where both work they are compared word by word; a difference means tokens[] was changed."),
    ("Confident / ambiguous / duplicate", "E2's verdict per word: one possible word, several, or words with "
     "identical KV entries that cannot be told apart."),
    ("Model check (fingerprint)", "Recomputes part of a session's KV cache from a model file to confirm the "
     "exact file made it; the gap is how far apart they are."),
    ("Memory image / memkv", "A RAM capture; memkv finds KV rows and word lists a running engine keeps there "
     "without a session-file header."),
    ("Model file (GGUF)", "The language model; needed to turn token IDs and KV entries back into words."),
    ("Carved", "Found inside a disk or memory image by its signature, including deleted session files."),
    ("Context window", "How much of a chat the model holds at once; older parts fall out."),
    ("SHA-256", "A file's fingerprint; any changed byte changes it, so a match shows the evidence is unchanged."),
]

METHOD = {
    "e1": ("E1, read from the saved word list", "exact"),
    "e2": ("E2, rebuilt from the model's working memory", "uncertain words are marked"),
    "mem-e1": ("E1, decoded from a word list found in RAM", "exact"),
}
CHAT_ROLES = ("system", "user", "assistant")
SPECIAL = re.compile(r"<\|[^|<>]{1,40}\|>")
ROLE = {"system": "System instructions", "user": "User", "assistant": "Assistant", None: "Unattributed text"}


def _when(iso_or_epoch) -> str:
    if iso_or_epoch is None:
        return "-"
    if isinstance(iso_or_epoch, (int, float)):
        t = _dt.datetime.fromtimestamp(iso_or_epoch, _dt.timezone.utc)
    else:
        t = _dt.datetime.strptime(iso_or_epoch, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc)
    return t.strftime("%d %b %Y, %H:%M:%S UTC")


def _size(n) -> str:
    if n is None or n < 0:
        return "-"
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:,.0f} {unit}" if unit == "bytes" else f"{n:,.1f} {unit}"
        n /= 1024


def _where(it: dict) -> str:
    """Plain description of where an item was found."""
    if it.get("discovered_via") == "carved":
        container = os.path.basename(it["source"].rsplit("@", 1)[0])
        return f"inside {container}, at byte {it['offset']:,} (0x{it['offset']:X})"
    return it["source"]


def _key(t: dict) -> tuple:
    return t["role"], t["text"].strip()


def _is_prefix(a: list[dict], b: list[dict]) -> bool:
    """Whether chat a is the start of chat b (a's last turn may be b's turn cut short)."""
    if not a or len(a) > len(b):
        return False
    if any(_key(x) != _key(y) for x, y in zip(a[:-1], b)):
        return False
    last, other = a[-1], b[len(a) - 1]
    return last["role"] == other["role"] and other["text"].strip().startswith(last["text"].strip())


def memory_conversations(memory: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split the word lists memkv decoded from RAM into conversations and the rest.

    A word list is a conversation if it has a system, user or assistant turn with text. Role markers
    do not appear by chance in unrelated arrays. A conversation becomes a record like a recovered
    slot, and is merged with the others. A leading fragment of template markers only is dropped.
    The rest is returned as found.
    """
    convs, other = [], []
    for res in memory:
        if res.get("status") != "ok":
            continue
        for run in res.get("e1_token_runs", []):
            if run.get("status") != "ok":
                continue
            turns = [dict(t) for t in run["turns"]]
            real = any(t.get("role") in CHAT_ROLES and t.get("text", "").strip() for t in turns)
            entry = {"item": f"{res['ingest']}-{run['id']}", "offset": run["offset"],
                     "n_tokens": run.get("n_tokens"), "input": res["input"], "text": run["text"]}
            if not real:
                other.append(entry)
                continue
            while turns and turns[0].get("role") not in CHAT_ROLES and not SPECIAL.sub(
                    "", turns[0].get("text", "")).strip():
                turns.pop(0)
            convs.append(dict(entry, status="ok", shown="mem-e1", turns=turns, model=res["model"],
                              from_memory=True))
    return convs, other


def merge(recovered: list[dict]) -> list[dict]:
    """Group recovered slots into conversations; each keeps its longest version and its sources."""
    ok = [r for r in recovered if r.get("status") == "ok"]
    ok.sort(key=lambda r: (-len(r["turns"]), r["shown"] != "e1", r["item"]))
    convs = []
    for r in ok:
        for c in convs:
            if _is_prefix(r["turns"], c["turns"]):
                c["sources"].append(r)
                break
        else:
            convs.append({"turns": r["turns"], "base": r, "sources": [r]})
    for c in convs:
        c["per_turn"] = [[s["item"] for s in c["sources"] if i < len(s["turns"])]
                         for i in range(len(c["turns"]))]
    convs.sort(key=lambda c: min(s["item"] for s in c["sources"]))
    return convs


# what a time found in memory is, by the pattern that found it (tokentrail/memtimes.py)
MEMORY_TIME_NAMES = {
    '"created" (API reply)': 'Reply time ("created")',
    '"created_at" (Ollama)': 'Ollama reply time ("created_at")',
    '"createdAt" (LM Studio)': 'LM Studio message time ("createdAt")',
    '"createdAt"': 'Created time ("createdAt")',
    '"timestamp"': 'Timestamp ("timestamp")',
    "HTTP Date header": 'HTTP reply time ("Date:" header)',
}


def _memory_time_rows(near: dict) -> list[tuple]:
    """Return one timeline row per time found in memory, naming the nearest chat.

    The same time at the same spot of one dump is one reply, however many chats it is near. The row
    says how many other chats it is near.
    """
    rows = []
    for (dump, off, t), (x, chats) in near.items():
        chats.sort()
        dist, first = chats[0]
        where = "inside this chat" if not dist else f"{dist:,} bytes from this chat"
        others = len(chats) - 1
        also = f"; also near {others} other chat{'s' if others > 1 else ''} ({', '.join(c for _, c in chats[1:])})" \
            if others else ""
        name = MEMORY_TIME_NAMES.get(x["what"], x["what"])
        source = f"{dump}@{off}: {x['text']}"
        rows.append((t, first, source, f"{name}, found {where} in memory{also}, not verified"))
    return rows


def build(case: Case, search: dict | None = None) -> dict:
    """Collect everything the report shows; search is the keyword search run for this report."""
    intact, broken = case.verify_log()
    recovered = case.recovered()
    items = case.items()
    memory = case.memory_results()
    mem_convs, mem_other = memory_conversations(memory)
    convs = merge(recovered + mem_convs)
    timeline = []  # file-system times: of files, and of carved items whose file the image's file system records
    near = {}  # (dump, offset, time) -> (the time found in memory, [(distance, chat item)])
    for it in items:
        # last access: for a file read in place, any read sets it, this acquisition's included
        accessed = ("last accessed (may include this acquisition)" if it.get("discovered_via") == "filesystem"
                    else "last accessed")
        events = (("crtime", "created"), ("mtime", "modified"), ("ctime", "changed (metadata)"), ("atime", accessed))
        rec = it.get("fs_record")
        where = it["source"]
        if rec:  # a carved item: name the file the image's file system records at that offset
            where += f" = {rec['path']}" + (" (deleted)" if rec["deleted"] else "")
        for k, what in events:
            if it.get(k) is not None:
                timeline.append((it[k], it["id"], where, what))
        for x in it.get("memory_times") or []:  # written in memory near a chat: grouped below
            key = (it["source"].rsplit("@", 1)[0], x["offset"], x["time"])
            near.setdefault(key, (x, []))[1].append((x["distance"], it["id"]))
    timeline += _memory_time_rows(near)
    for man in case.manifests():  # memory images: when captured, and the dumped process's start
        cap = man.get("capture")
        if not cap:
            continue
        timeline.append((cap["captured"], man.get("ingest", ""), man["input"],
                         f"memory captured ({cap['source']})"))
        if cap.get("process_started") is not None:
            who = " ".join(x for x in (cap.get("process"), f"(pid {cap['process_id']})"
                                       if cap.get("process_id") is not None else None) if x)
            timeline.append((cap["process_started"], man.get("ingest", ""), man["input"],
                             f"process started{': ' + who if who else ''} (minidump header)"))
    timeline.sort(key=lambda r: r[0])
    actions = case.actions()
    bad_manifests = []  # ingests whose manifest is gone or differs from the hash logged when it was written
    for a in actions:
        d = a["details"] if isinstance(a["details"], dict) else {}
        if a["action"] == "ingest" and d.get("ingest"):
            label = d["ingest"]
            p = case.root / "ingest" / label / "manifest.json"
            if not p.exists():
                bad_manifests.append(f"{label}: manifest missing, so its evidence is not in this report")
            elif hashlib.sha256(p.read_bytes()).hexdigest() != d.get("manifest_sha256"):
                bad_manifests.append(f"{label}: manifest changed after ingest")
    return {"case": case.meta(), "generated_utc": utc_now(), "log_intact": intact, "log_broken_at": broken,
            "log_entries": len(actions), "log_last_sha256": case._last_line_sha(),
            "bad_manifests": bad_manifests,
            "actions": actions, "ingests": case.manifests(), "items": items,
            "recovered": recovered, "conversations": convs, "search": search, "timeline": timeline,
            "memory": memory, "memory_conversations": mem_convs, "memory_other": mem_other}


def _text(s: str) -> str:
    """Escape text and turn recovery markers into readable highlighted words."""
    out, last = [], 0
    for m in MARKER.finditer(s):
        out.append(html.escape(s[last:m.start()]))
        kind, pos, body = m.groups()
        if kind == "AMBIGUOUS":
            words, more = body, ""
            if " +" in body and body.endswith("more"):
                words, more = body.rsplit(" +", 1)
                more = f" (+{more.split()[0]} other possibilities)"
            shown = " / ".join(w.strip() or "␣" for w in words.split("|"))
            tip = f"Token {pos}: the tool could not tell which of these words was used{more}."
            out.append(f'<mark class="unsure" title="{html.escape(tip)}">[{html.escape(shown)}?]</mark>')
        else:
            tip = f"Token {pos}: several words give identical memory traces ({body}); it cannot be read."
            out.append(f'<mark class="unsure" title="{html.escape(tip)}">[unreadable word]</mark>')
        last = m.end()
    out.append(html.escape(s[last:]))
    return "".join(out)


def _uncertain(turns: list[dict]) -> int:
    return sum(len(MARKER.findall(t["text"] + (t.get("reasoning") or ""))) for t in turns)


def _conversation(n: int, c: dict) -> str:
    base, srcs = c["base"], c["sources"]
    how, note = METHOD[base["shown"]]
    roles = [t["role"] for t in c["turns"]]
    nu, na = roles.count("user"), roles.count("assistant")
    def where(s_):
        if s_.get("from_memory"):
            return f"{html.escape(s_['item'])} (RAM, byte 0x{s_['offset']:X})"
        return html.escape(s_["item"])

    kind = "copies in memory images" if all(s_.get("from_memory") for s_ in srcs) else "saved session(s)"
    head = (f"<h3 id='conversation-{n}'>Conversation {n}</h3><p class='meta'>{nu} user message{'s' * (nu != 1)}, "
            f"{na} assistant repl{'ies' if na != 1 else 'y'}. {how} ({note}). Found in "
            f"{len(srcs)} {kind}: {', '.join(where(s_) for s_ in srcs)}. "
            f"Model: {html.escape(os.path.basename(base['model']['path']))}.</p>")
    for src in srcs:
        cc = src.get("comparison") or {}
        if cc.get("disagree"):
            head += (f"<p class='bad'>⚠ In {html.escape(src['item'])}, E1 (the saved word list) and E2 (the "
                     f"model's memory) differ in {cc['disagree']} word(s); the text below is E1. See Possible "
                     "tampering for what the model actually processed.</p>")
        warn = ((src.get("model") or {}).get("check") or {}).get("warning")
        if warn:
            head += f"<p class='bad'>⚠ {html.escape(src['item'])}: {html.escape(warn)}</p>"
    rows = []
    for t, from_ in zip(c["turns"], c["per_turn"]):
        role = t["role"] if t["role"] in ROLE else None
        cut = "" if t["closed"] else " <span class='tag'>unfinished</span>"
        reasoning = ""
        if t.get("reasoning"):
            reasoning = ("<details><summary>Model's private reasoning (not shown to the user)</summary>"
                         f"<div class='text'>{_text(t['reasoning'])}</div></details>")
        rows.append(f"<div class='msg {role or 'none'}'><div class='who'>{ROLE[role]}{cut}"
                    f"<span class='src'>{html.escape(', '.join(from_))}</span></div>{reasoning}"
                    f"<div class='text'>{_text(t['text'])}</div></div>")
    other = "e2" if base["shown"] == "e1" else "e1"
    alt = ""
    if (base.get(other) or {}).get("status") == "ok":
        alt = (f"<details><summary>The same session recovered by the other method: {METHOD[other][0]}"
               f"</summary><div class='text'>{_text(base[other]['text'])}</div></details>")
    return f"<section class='conv'>{head}{''.join(rows)}{alt}</section>"


def _other_word_lists(other: list[dict]) -> str:
    """Word lists decoded from RAM that are not recognisable as a conversation, shown as found."""
    if not other:
        return ""
    e = html.escape
    rows = "".join(
        f"<details><summary>{e(o['item'])}: {o['n_tokens']} tokens at byte 0x{o['offset']:X} of "
        f"{e(os.path.basename(o['input']))}</summary><div class='text'>{_text(o['text'])}</div></details>"
        for o in other)
    return (f"<h3 id='other-word-lists'>Other word lists found in RAM ({len(other)}, not recognised as a conversation)</h3>"
            "<p class='muted'>These number arrays matched the shape of a word list but contain no chat "
            "roles (system, user, assistant); decoded with the model's vocabulary they are shown as found. "
            "Most are unrelated data that happens to look like token IDs.</p>" + rows)


def _method(r: dict, k: str) -> str:
    """Result of one method for one session."""
    x = r.get(k)
    if not x:
        return "not run"
    cut = " <span class='tag'>file cut short</span>" if x.get("truncated") else ""
    if x["status"] != "ok":
        return f"{html.escape(x['status'])}: {html.escape(x.get('error', ''))}{cut}"
    n_msg = sum(1 for t in x["turns"] if t["role"] in ("user", "assistant"))
    if k == "e1":
        note = f" <span class='tag'>{html.escape(x['note'])}</span>" if x.get("note") else ""
        return f"✔ {x['n_tokens']} tokens, {n_msg} message(s){cut}{note}"
    unsure = _uncertain(x["turns"])
    cells = f"{x['cells_read']} of {x['cells_total']} cells" if x.get("truncated") else f"{x['cells']} cells"
    return f"✔ {cells}, {n_msg} message(s), {unsure} uncertain word(s){cut}"


def _compare(r: dict) -> str:
    cc = r.get("comparison")
    if not cc:
        return "-"
    if cc["disagree"]:
        return f"<span class='bad'>✘ {cc['disagree']} of {cc['compared']} words differ</span>"
    return f"<span class='good'>✔ all {cc['compared']} words agree</span>"


def _model(r: dict) -> str:
    m = r.get("model")
    if not m:
        return "-"
    chk = m.get("check") or {}
    label = {"exact_file": "✔ exact file", "same_model": "⚠ same model, other file",
             "not checked": "⚠ not checked"}.get(chk.get("label"), chk.get("label", ""))
    return f"{html.escape(os.path.basename(m['path']))}<br>{html.escape(label)}"


def _gap(x) -> str:
    return "-" if x is None else f"{x:.2e} ({x:.4%})"


def _session(r: dict, items: list[dict]) -> str:
    """One session: where it was found, each method's result and confidence, and its transcripts."""
    e = html.escape
    it = next((x for x in items if x["id"] == r["item"]), {})
    head = f"<h3>{e(r['item'])}</h3><p class='meta'>Found {e(_where(it) if it else r['source'])}."
    if r["status"] != "ok":
        return head + f"</p><p class='bad'>Not recovered: {e(r['error'])}</p>"
    head += f" Shown first in the conversations: {METHOD[r['shown']][0]}.</p>"
    rows = []
    e1 = r.get("e1")
    if e1:
        conf = "exact (a lookup of the stored ids)" if e1["status"] == "ok" else "-"
        rows.append(f"<tr><td>E1 (saved word list)</td><td>{_method(r, 'e1')}</td><td>{conf}</td></tr>")
    e2 = r.get("e2")
    if e2:
        conf = "-"
        if e2["status"] == "ok":
            v = e2.get("verdicts") or {}
            parts = [f"{v.get(k, 0)} {k}" for k in ("confident", "ambiguous", "duplicate")]
            kc = e2.get("k_check") or {}
            if kc.get("status") == "done":
                k = (f"K check: {kc['agree']} of {kc['checked']} confident cells match the key and value "
                     "recomputed from the model file")
            else:
                k = f"K check not possible: {e(kc.get('reason', ''))}"
            conf = f"{', '.join(parts)} cells ({e(e2.get('cache_type', ''))} cache)<br>{k}"
        rows.append(f"<tr><td>E2 (model's memory)</td><td>{_method(r, 'e2')}</td><td>{conf}</td></tr>")
    if r.get("comparison"):
        rows.append(f"<tr><td>E1 vs E2</td><td colspan='2'>{_compare(r)}</td></tr>")
    table = ("<table><tr><th>Method</th><th>Result</th><th>Confidence</th></tr>" + "".join(rows)
             + "</table>")
    texts = "".join(
        f"<details{' open' if k == r['shown'] else ''}><summary>{METHOD[k][0]}: transcript</summary>"
        f"<div class='text'>{_text(r[k]['text'])}</div></details>"
        for k in ("e1", "e2") if (r.get(k) or {}).get("status") == "ok")
    return head + table + texts


SHAPE_ROWS = [("name", "Name"), ("architecture", "Architecture"), ("file_type", "Quantisation (file type)"),
              ("n_layer", "Layers"), ("n_vocab", "Vocabulary"), ("n_embd", "Embedding width"),
              ("n_head", "Attention heads"), ("n_head_kv", "KV heads"), ("head_dim", "Head width"),
              ("tok_embd_type", "token_embd type"), ("attn_k0_type", "blk.0.attn_k type"),
              ("attn_v0_type", "blk.0.attn_v type")]
NOISE_FLOOR = {"F16": 1e-4, "Q8_0": 2e-3}  # the cache's own rounding (recovery/verdicts.py)


def _shape_table(sh: dict) -> str:
    e = html.escape
    return "<table><tr><th>Model shape</th><th>Value</th></tr>" + "".join(
        f"<tr><td>{n}</td><td>{e(str(sh.get(k) if sh.get(k) is not None else '-'))}</td></tr>"
        for k, n in SHAPE_ROWS) + "</table>"


def _memory_model_check(res: dict) -> str:
    """A memory image's model check.

    RAM has no session header, so the slot check cannot run. Instead every candidate model was run
    on the image, and the one that rebuilt the most was kept. The choice rests on either:
    - E2 conversations: layer-0 V rows the model computes, found in RAM. A median gap at the cache's
      noise floor means the exact file.
    - E1 word lists only: the model's vocabulary decodes them. That shows the model family, not the
      exact file.
    """
    e = html.escape
    head = f"{e(res['ingest'])} (memory image <code>{e(os.path.basename(res['input']))}</code>)"
    if res.get("status") != "ok":
        return f"<h3>{head}: ⚠ not checked</h3><p>Not recovered: {e(res.get('error', ''))}</p>"
    m, f = res["model"], res["found"]
    e2 = res.get("e2_sessions") or []

    def exact(x):
        return x.get("median_v_gap") is not None and x["median_v_gap"] <= NOISE_FLOOR.get(
            str(x.get("cache_type", "")).upper(), 1e-4)

    if any(exact(x) for x in e2):
        label, why = "✔ exact file", ("the model's working memory (E2) recomputed from this file matches RAM at "
                                     "the cache's noise floor")
    elif e2:
        label, why = "⚠ same model, another file", ("the model's working memory (E2) matches, but above the "
                                                    "cache's noise floor")
    elif f.get("token_runs"):
        label, why = "⚠ vocabulary only", ("only word lists (E1) were found: this file's vocabulary decodes them "
                                           "into text, which fits this family of models but does not prove the "
                                           "exact file")
    else:
        label, why = "✘ nothing rebuilt", "no candidate file rebuilt anything from this image"
    out = [f"<h3>{head}: {e(label)}</h3>",
           f"<p>Used: <code>{e(os.path.basename(m['path']))}</code> <code class='hash'>{e(m['sha256'])}</code> · "
           f"rests on: {e(why)}.</p>",
           _shape_table(m.get("shape") or m.get("fingerprint") or {})]
    if e2:
        out.append("<table><tr><th>E2 conversation</th><th>Cache</th><th>Cells</th><th>Median gap V</th>"
                   "<th>Means</th></tr>" + "".join(
                       f"<tr><td>{e(x['id'])}</td><td>{e(str(x.get('cache_type', '-')))}</td>"
                       f"<td>{x.get('cells_read', '-')}</td><td>{_gap(x.get('median_v_gap'))}</td>"
                       f"<td>{'exact file' if exact(x) else 'same model, another file'}</td></tr>"
                       for x in e2) + "</table>")
    cands = res.get("candidates") or []
    if cands:
        rows = []
        for c in cands:
            if c.get("error"):
                result, why_c = "failed", c["error"]
            else:
                result = "used" if c["path"] == m["path"] else "not used"
                why_c = "rebuilt the most" if c["path"] == m["path"] else "rebuilt less"
            cf = c.get("found") or {}
            rows.append(f"<tr><td><code>{e(os.path.basename(c['path']))}</code></td><td>{result}</td>"
                        f"<td>{cf.get('kv_v_cells', '-')}</td><td>{cf.get('token_runs', '-')}</td>"
                        f"<td>{e(why_c)}</td></tr>")
        out.append("<table><tr><th>Candidate file</th><th>Result</th><th>E2 cells</th><th>E1 word lists</th>"
                   "<th>Why</th></tr>" + "".join(rows) + "</table>")
    return "".join(out)


def _model_check(r: dict) -> str:
    """One session's model check: the chosen file, its gaps and shape, and every candidate."""
    e = html.escape
    m = r.get("model") or {}
    chk = m.get("check") or r.get("model_check") or {}
    if not chk:
        return ""
    label = {"exact_file": "✔ exact file", "same_model": "⚠ same model, another file",
             "not checked": "⚠ not checked", "no_match": "✘ no file matches"}.get(chk.get("label"), "")
    out = [f"<h3>{e(r['item'])}: {e(label)}</h3>"]
    if chk.get("label") == "not checked":
        out.append(f"<p>The slot could not be checked ({e(chk.get('reason', ''))}).</p>")
    if m:
        how = "the KV cache alone (tokens[] did not fit)" if chk.get("kv_only") else (
            chk.get("tokens_from") or "-")
        out.append(f"<p>Used: <code>{e(os.path.basename(m['path']))}</code> · median gap V "
                   f"{_gap(chk.get('v_gap'))}, K {_gap(chk.get('k_gap'))} · tokens for the check from {e(how)}"
                   f"</p>")
        out.append(_shape_table(m.get("shape") or {}))
    ss = chk.get("slot_shape") or {}
    if ss:
        out.append("<p class='muted'>Slot: " + e(", ".join(f"{k} {v}" for k, v in ss.items())) + "</p>")
    cands = chk.get("candidates") or []
    if cands:
        out.append("<table><tr><th>Candidate file</th><th>Result</th><th>Median gap V</th><th>Median gap K</th>"
                   "<th>Why</th></tr>" + "".join(
                       f"<tr><td><code>{e(os.path.basename(c['path']))}</code></td><td>{e(c['label'])}</td>"
                       f"<td>{_gap(c.get('v_gap'))}</td><td>{_gap(c.get('k_gap'))}</td>"
                       f"<td>{e(c.get('reason') or ('used' if c['path'] == m.get('path') else ''))}</td></tr>"
                       for c in cands) + "</table>")
    return "".join(out)


def _memory(res: dict, conv_of: dict | None = None) -> str:
    """One memory image's memkv result: what was found and not found, and each rebuilt conversation."""
    e = html.escape
    head = f"<h3>{e(res['ingest'])}: <code>{e(os.path.basename(res['input']))}</code></h3>"
    hashed = ("✔ unchanged since ingest" if res.get("hash_verified")
              else "<span class='bad'>✘ changed since ingest</span>")
    if res["status"] != "ok":
        return head + f"<p>Hash check: {hashed}.</p><p class='bad'>Not recovered: {e(res['error'])}</p>"
    f, m = res["found"], res["model"]
    failed = f", {f['token_runs_failed']} not decodable" if f.get("token_runs_failed") else ""
    out = [head, f"<p class='meta'>Hash check: {hashed} · model <code>{e(os.path.basename(m['path']))}</code> "
                 f"<code class='hash'>{e(m['sha256'])}</code> · cache layouts checked: "
                 f"{e(', '.join(res['layouts_checked']) or 'none')}</p>",
           "<table><tr><th>Searched for</th><th>Found</th></tr>"
           f"<tr><td>E2: the model's working memory (header-less layer-0 V rows)</td><td>{f['kv_v_sessions']} "
           f"conversation(s), {f['kv_v_cells']} cells in {f['kv_v_blocks']} block(s)</td></tr>"
           f"<tr><td>E1: word lists (header-less token-ID arrays)</td><td>{f['token_runs']} decoded{failed}"
           "</td></tr>"
           f"<tr><td>Chat text fragments (UTF-8 / UTF-16)</td><td>{f['chat_text_fragments']}</td></tr>"
           f"<tr><td>Saved session files with a header (ggsq/ggsn)</td><td>{f['headered_slots']}</td></tr></table>"]
    if res.get("not_found"):
        out.append("<p>Not found:</p><ul>" + "".join(f"<li>{e(x)}</li>" for x in res["not_found"]) + "</ul>")
    others = [c for c in res.get("candidates", []) if c["path"] != m["path"]]
    if others:
        out.append("<p class='muted'>Other model files tried: " + e("; ".join(
            f"{os.path.basename(c['path'])}: " + (c["error"] if c.get("error") else
                                                   f"{c['found']['kv_v_cells']} cells, {c['found']['token_runs']} arrays")
            for c in others)) + "</p>")
    for s_ in res.get("e2_sessions", []):
        v = s_.get("verdicts") or {}
        conf = ", ".join(f"{v.get(k, 0)} {k}" for k in ("confident", "ambiguous", "duplicate"))
        out.append(f"<h4>{e(s_['id'])}: E2, rebuilt from the model's working memory</h4><p class='meta'>At byte "
                   f"0x{s_['offset']:X}–0x{s_['end_offset']:X} · {e(s_['cache_type'])} cache · {s_['cells_read']} cells "
                   f"in {len(s_['blocks'])} block(s), {len(s_['gaps'])} gap(s), {len(s_['copies'])} other cop(ies) in RAM · "
                   f"{conf} · median gap {s_['median_v_gap']:.2e}</p><div class='text'>{_text(s_['text'])}</div>")
    runs = [t for t in res.get("e1_token_runs", []) if t.get("status") == "ok"]
    if runs:  # the text itself is in "Fully reconstructed conversations" (or its other word lists)
        conv_of = conv_of or {}
        rows = []
        for t in runs:
            n = conv_of.get(f"{res['ingest']}-{t['id']}")
            shown = f"Conversation {n}" if n else "other word lists (not a conversation)"
            rows.append(f"<tr><td>{e(t['id'])}</td><td>0x{t['offset']:X}</td><td>{e(t['token_format'])}</td>"
                        f"<td>{t['n_tokens']}</td><td>{len(t['copies'])}</td><td>{shown}</td></tr>")
        out.append("<h4>Word lists decoded from RAM (E1)</h4><p class='muted'>Their text is in Fully "
                   "reconstructed conversations.</p><table><tr><th>Word list</th><th>At byte</th><th>Format</th>"
                   "<th>Tokens</th><th>Other copies</th><th>Shown under</th></tr>" + "".join(rows) + "</table>")
    if res.get("cross_check"):
        out.append("<p>E1 vs E2 in RAM: " + e("; ".join(
            f"{c['e2_session']} and {c['e1_session']}: {c['match'].replace('_', ' ')}" for c in res["cross_check"]))
            + "</p>")
    if res.get("chat_texts"):
        out.append("<details><summary>Chat text fragments found in RAM</summary><table><tr><th>At byte</th>"
                   "<th>Encoding</th><th>Characters</th><th>Start of the text</th></tr>" + "".join(
                       f"<tr><td>0x{c['offset']:X}</td><td>{e(c['encoding'])}</td><td>{c['chars']}</td>"
                       f"<td>{e(c['preview'])}</td></tr>" for c in res["chat_texts"]) + "</table></details>")
    return "".join(out)


def _keywords(search: dict | None) -> str:
    """The keyword search run for this report: counts and one row per hit."""
    e = html.escape
    if not search:
        return "<p>No keywords were given for this report.</p>"
    counts = ", ".join(f"<b>{e(k)}</b>: {n}" for k, n in search["counts"].items())
    head = (f"<p>Searched {_when(search['searched_utc'])} in: {e('; '.join(search['searched']))}. "
            f"Hits per keyword: {counts}.</p>")
    rows = []
    for h in search["hits"]:
        if h["where"] == "transcript":
            where = (f"{e(h['item'])} · {h['method'].upper()} · message {h['message'] + 1} "
                     f"({e(ROLE.get(h['role'], 'unattributed'))}{', reasoning' if h['in_reasoning'] else ''})")
            if h.get("offset") is not None:  # older search.json files have no token field
                where += f" · token {h['token']}, byte {h['offset']:,}"
        else:
            where = f"evidence <code>{e(os.path.basename(h['file']))}</code> @ byte {h['offset']:,} ({h['encoding']})"
        ctx = e(h["context"])
        ctx = re.sub(re.escape(e(h["keyword"])), lambda m: f"<mark>{m.group(0)}</mark>", ctx, flags=re.I)
        rows.append(f"<tr><td>{e(h['keyword'])}</td><td>{where}</td><td>{ctx}</td></tr>")
    if not rows:
        return head + "<p>No hits.</p>"
    return head + ("<table><tr><th>Keyword</th><th>Where</th><th>Context</th></tr>" + "".join(rows)
                   + "</table>")


def _tamper(r: dict) -> str:
    cc, e = r["comparison"], html.escape
    rows = "".join(
        f"<tr><td>{d['pos']}</td><td><code>{e(d['stored_text'])}</code></td>"
        f"<td><code>{e(' / '.join(d['kv_text']))}</code>{' (uncertain)' if d['kv_status'] != 'confident' else ''}"
        f"</td></tr>" for d in cc["differences"])
    more = "" if len(cc["differences"]) == cc["disagree"] else f"<p>First {len(cc['differences'])} shown.</p>"
    kv = ""
    if (r.get("e2") or {}).get("text"):
        kv = ("<details><summary>The whole conversation as the model's memory shows it (E2)</summary>"
              f"<div class='text'>{_text(r['e2']['text'])}</div></details>")
    return (f"<h3>{e(r['item'])}: {cc['disagree']} of {cc['compared']} words differ</h3>"
            "<table><tr><th>Position</th><th>Saved word list says</th><th>Model's memory says</th></tr>"
            f"{rows}</table>{more}{kv}")


def _logo() -> str:
    """The TokenTrail logo as an inline image (the report stays one file); empty if it is missing."""
    try:
        data = base64.b64encode(LOGO.read_bytes()).decode("ascii")
    except OSError:
        return ""
    return f'<img class="logo" src="data:image/png;base64,{data}" alt="TokenTrail logo" width="56" height="56">'


def _contents(rep: dict, n_convs: int, tamper: bool) -> str:
    """Table of contents: a link to every section, and to every conversation under its section."""
    convs = [(f"conversation-{i}", f"Conversation {i}") for i in range(1, n_convs + 1)]
    if rep["memory_other"]:
        convs.append(("other-word-lists", "Other word lists found in RAM"))
    entries = [("summary", "Summary", []), ("activity-log", "Appendix: examiner activity log", []),
               ("glossary", "Glossary terms", [])]
    if tamper:
        entries.append(("tampering", "Possible tampering", []))
    entries.append(("conversations", "Fully reconstructed conversations", convs))
    if rep["memory"]:
        entries.append(("memory", "Recovered from memory images", []))
    entries += [("sessions", "Recovered sessions", [("transcripts", "Transcript per session")]),
                ("model-check", "Model check", []), ("keyword-hits", "Keyword hits", []),
                ("evidence", "Evidence and integrity", []), ("timeline", "Timeline", []),
                ("limits", "What this report cannot show", [])]

    def link(i, t):
        return f'<a href="#{i}">{html.escape(t)}</a>'

    items = "".join(
        f"<li>{link(i, t)}" + (f"<ol>{''.join(f'<li>{link(ci, ct)}</li>' for ci, ct in sub)}</ol>" if sub else "")
        + "</li>" for i, t, sub in entries)
    return f'<nav class="toc" aria-label="Table of contents"><h2 id="contents">Table of contents</h2><ol>{items}</ol></nav>'


def render(rep: dict) -> str:
    """Return the report as HTML."""
    c, convs, rec = rep["case"], rep["conversations"], rep["recovered"]
    ok = [r for r in rec if r["status"] == "ok"]
    failed = [r for r in rec if r["status"] != "ok"]
    slots = [it for it in rep["items"] if it["kind"] in ("llama_slot", "llama_session")]
    unsure = sum(_uncertain(r["turns"]) for r in ok)
    unchanged = all(g.get("input_unchanged") is not False for g in rep["ingests"]) and \
        all(r.get("hash_verified") for r in rec) and all(m.get("hash_verified") for m in rep["memory"])
    e = html.escape

    sources = "; ".join(f"{e(g.get('evidence_type') or g['mode'])} <code>{e(os.path.basename(g['input']))}</code>"
                        for g in rep["ingests"]) or "no evidence yet"
    summary = [
        f"Evidence examined: {sources}.",
        f"{len(slots)} saved conversation session(s) were found"
        + (f", {sum(1 for s in slots if s['discovered_via'] == 'carved')} of them inside a disk or memory image."
           if slots else "."),
        (f"<b>{len(convs)} distinct conversation(s)</b> were reconstructed: from {len(ok)} recovered "
         f"session file(s) and {len(rep['memory_conversations'])} word list(s) found in memory images."
         if convs else "No conversation has been reconstructed yet." if (rec or rep["memory"])
         else "No recovery has been run yet."),
    ]
    if unsure:
        summary.append(f"{unsure} word(s) could not be determined with certainty; they are highlighted "
                       "<mark class='unsure'>[like this?]</mark>. Hover over one for details.")
    if failed:
        summary.append(f"{len(failed)} session(s) could not be recovered (see Recovered sessions).")
    mem_ok = [m for m in rep["memory"] if m["status"] == "ok"]
    if rep["memory"]:
        n_e2 = sum(m["found"]["kv_v_sessions"] for m in mem_ok)
        n_e1 = sum(m["found"]["token_runs"] for m in mem_ok)
        summary.append(f"Memory image(s): {n_e2} conversation(s) rebuilt from the model's working memory and "
                       f"{n_e1} word list(s) decoded, found directly in RAM (see Recovered from memory images).")
    checked = [r for r in ok if r.get("comparison")]
    flagged = [r for r in checked if r["comparison"]["disagree"]]
    if flagged:
        summary.append(f"<b class='bad'>In {len(flagged)} session(s) E1 (the saved word list) and E2 (the "
                       "model's memory) do not agree</b>: see Possible tampering.")
    warned = [r for r in ok if ((r.get("model") or {}).get("check") or {}).get("warning")]
    if warned:
        summary.append(f"<b class='bad'>{len(warned)} session(s) were recovered with a model file that is not "
                       "confirmed as the exact file</b>: see Recovered sessions.")

    if rep["search"]:
        n = len(rep["search"]["hits"])
        summary.append(f"Keyword search: {n} hit(s) for {len(rep['search']['keywords'])} keyword(s); see "
                       "Keyword hits.")

    def badge(good, yes, no):
        return f"<li class='{'good' if good else 'bad'}'>{'✔' if good else '✘'} {yes if good else no}</li>"

    badges = (badge(unchanged, "The evidence was not changed between acquisition and analysis.",
                    "A hash check failed: some evidence changed after it was acquired.")
              + badge(rep["log_intact"],
                      f"The activity log's hash chain is unbroken ({rep['log_entries']} entries). Its last entry's "
                      f"SHA-256 is <code>{rep['log_last_sha256']}</code>: compare it with an earlier copy to "
                      "catch entries removed from the end.",
                      "The activity log is missing, so the case cannot be checked." if rep["log_broken_at"] is None
                      else f"The activity log was edited (entry {rep['log_broken_at']} does not match).")
              + badge(not rep["bad_manifests"],
                      "Every ingest's manifest matches the hash logged when it was written.",
                      "Evidence records do not match the activity log: "
                      + "; ".join(e(x) for x in rep["bad_manifests"]) + ".")
              + (badge(not flagged, f"E1 and E2 agree word for word ({len(checked)} session(s) with both).",
                       f"E1 and E2 disagree in {len(flagged)} session(s).") if checked else ""))

    conv_of = {s_["item"]: i for i, cv in enumerate(convs, 1) for s_ in cv["sources"]}
    conv_html = "".join(_conversation(i, cv) for i, cv in enumerate(convs, 1)) or \
        "<p>No conversation has been recovered yet.</p>"

    sess = []
    for r in rec:
        it = next((x for x in rep["items"] if x["id"] == r["item"]), {})
        if r["status"] == "ok":
            cols = f"<td>{_method(r, 'e1')}</td><td>{_method(r, 'e2')}</td><td>{_compare(r)}</td>"
        else:
            cols = f"<td colspan='3'><span class='bad'>Not recovered: {e(r['error'])}</span></td>"
        sess.append(f"<tr><td>{e(r['item'])}</td><td>{e(_where(it) if it else r['source'])}</td>"
                    f"<td>{_when(r.get('mtime'))}</td><td>{_model(r)}</td>{cols}"
                    f"<td>{'✔' if r['hash_verified'] else '✘'}</td></tr>")
    sess_html = ("<table><tr><th>Session</th><th>Found</th><th>File last modified</th><th>Model file</th>"
                 "<th>E1 (saved word list)</th><th>E2 (model's memory)</th><th>E1 vs E2</th><th>Unchanged</th>"
                 "</tr>" + "".join(sess) + "</table>") if sess else "<p>None yet.</p>"
    tamper = "".join(_tamper(r) for r in flagged)

    acq = "".join(
        f"<tr><td>{e(g['ingest'])}</td><td>{e(g.get('evidence_type') or g['mode'])}</td>"
        f"<td><code>{e(g['input'])}</code></td><td>{_size(g.get('input_size'))}</td>"
        f"<td><code class='hash'>{e(g.get('input_sha256') or 'per item, see below')}</code></td>"
        f"<td>{_when(g['acquired_utc'])}</td></tr>" for g in rep["ingests"])
    kinds = {"llama_slot": "llama.cpp session (slot) file", "llama_session": "llama.cpp session file",
             "sqlite_db": "chat database (SQLite)", "gguf_model": "language model file",
             "lmstudio_json": "LM Studio chat file"}
    itm = "".join(
        f"<tr><td>{e(it['id'])}</td><td>{e(kinds.get(it['kind'], it['kind']))}</td><td>{e(_where(it))}</td>"
        f"<td>{_size(it['size'])}</td><td><code class='hash'>{e(it['sha256'])}</code></td></tr>"
        for it in rep["items"])
    used = sorted({(r["model"]["path"], r["model"]["sha256"]) for r in ok}
                  | {(m["model"]["path"], m["model"]["sha256"]) for m in rep["memory"] if m["status"] == "ok"})
    models = "".join(f"<tr><td><code>{e(p)}</code></td><td><code class='hash'>{e(s)}</code></td></tr>"
                     for p, s in used)

    tl = "".join(f"<tr><td>{_when(t)}</td><td>{e(item)}</td><td><code>{e(src)}</code></td><td>{e(what)}</td></tr>"
                 for t, item, src, what in rep["timeline"])
    per_session = "".join(_session(r, rep["items"]) for r in rec)
    checks = "".join(_model_check(r) for r in rec) + "".join(_memory_model_check(m) for m in rep["memory"])
    def when(t):  # a hand-edited log line may hold any value here
        try:
            return _when(t)
        except (ValueError, TypeError, OverflowError, OSError):
            return e(str(t))

    acts = "".join(f"<tr><td>{when(x['utc'])}</td><td>{e(str(x['action']))}</td>"
                   f"<td>{e(str(x['user']))}@{e(str(x['host']))}</td>"
                   f"<td><code class='hash'>{e(str(x['prev_sha256'])[:16])}…</code></td></tr>" for x in rep["actions"])

    title = f"TokenTrail report: {c['case_id']}"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)}</title>
<style>
:root {{ --bg:#fff; --fg:#1d1d1f; --muted:#5f6368; --line:#d9dce1; --card:#f6f7f9; --user:#e8f0fe;
  --asst:#f1f3f4; --sys:#fff8e1; --mark:#ffe58f; --good:#137333; --bad:#c5221f; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#16181c; --fg:#e8eaed; --muted:#9aa0a6; --line:#3c4043;
  --card:#202327; --user:#1f2d44; --asst:#26292e; --sys:#3a3320; --mark:#6b5900; --good:#81c995; --bad:#f28b82; }} }}
* {{ box-sizing:border-box }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif }}
main {{ max-width:960px; margin:0 auto; padding:24px 16px 64px }}
h1 {{ font-size:1.6rem; margin:0 }}
.title {{ display:flex; align-items:center; gap:12px; margin:0 0 6px }} .logo {{ flex:none }}
.toc {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:4px 18px 10px; margin:16px 0 }}
.toc h2 {{ margin-top:12px; border:0; font-size:1.15rem }} .toc ol {{ margin:4px 0; padding-left:22px }}
.toc li {{ margin:2px 0 }} .toc a {{ color:inherit }} .toc a:hover {{ color:var(--good) }}
h2, h3 {{ scroll-margin-top:12px }} h2 {{ margin-top:2.2rem; border-bottom:1px solid var(--line); padding-bottom:4px }}
.meta, .muted {{ color:var(--muted) }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 18px; margin:12px 0 }}
.badges {{ list-style:none; padding:0 }} .good {{ color:var(--good) }} .bad {{ color:var(--bad) }}
table {{ border-collapse:collapse; width:100%; margin:8px 0; font-size:.9rem; display:block; overflow-x:auto }}
th, td {{ border:1px solid var(--line); padding:6px 8px; text-align:left; vertical-align:top }}
th {{ background:var(--card) }}
code {{ font-size:.85em }} .hash {{ word-break:break-all }}
.conv {{ border:1px solid var(--line); border-radius:12px; padding:4px 16px 12px; margin:16px 0 }}
.msg {{ border-radius:10px; padding:8px 12px; margin:10px 0 }}
.msg.user {{ background:var(--user); margin-left:12% }} .msg.assistant {{ background:var(--asst); margin-right:12% }}
.msg.system {{ background:var(--sys) }} .msg.none {{ border:1px dashed var(--line) }}
.who {{ font-weight:600; font-size:.85rem; margin-bottom:4px }}
.src {{ float:right; font-weight:400; color:var(--muted); font-size:.75rem }}
.tag {{ font-weight:400; font-size:.75rem; border:1px solid var(--line); border-radius:6px; padding:0 5px }}
.text {{ white-space:pre-wrap; word-wrap:break-word }}
mark.unsure {{ background:var(--mark); color:inherit; border-radius:3px; padding:0 2px; cursor:help }}
details {{ margin:4px 0 8px; font-size:.9rem }} summary {{ cursor:pointer; color:var(--muted) }}
dt {{ font-weight:600 }} dd {{ margin:0 0 8px 0 }}
@media print {{ .msg.user, .msg.assistant {{ margin-left:0; margin-right:0 }} details {{ display:block }} }}
</style></head><body><main>
<header class="title">{_logo()}<h1>TokenTrail examiner report</h1></header>
<p class="meta">Case <b>{e(c['case_id'])}</b> · Examiner <b>{e(c['examiner'])}</b> · case opened {_when(c['created_utc'])}
 · report generated {_when(rep['generated_utc'])}</p>

{_contents(rep, len(convs), bool(tamper))}

<h2 id="summary">Summary</h2>
<div class="card"><p>{'</p><p>'.join(summary)}</p><ul class="badges">{badges}</ul></div>

<h2 id="activity-log">Appendix: examiner activity log</h2>
<p class="muted">Each entry carries the fingerprint of the entry before it, so any later edit is detected.</p>
<table><tr><th>Time</th><th>Action</th><th>By</th><th>Previous entry SHA-256</th></tr>{acts}</table>

<h2 id="glossary">Glossary terms</h2>
<table><tr><th>Item</th><th>Description</th></tr>{''.join(f'<tr><td>{e(k)}</td><td>{e(v)}</td></tr>' for k, v in GLOSSARY)}</table>

{f"<h2 id='tampering'>Possible tampering</h2><p>In these sessions E1 (the saved word list, tokens[]) says something different "
   "from E2 (the model's working memory) at the positions below. The working memory is what the model actually processed."
   f"</p>{tamper}" if tamper else ""}

<h2 id="conversations">Fully reconstructed conversations</h2>
<p class="muted">Each conversation is shown once, in order. When the same chat was saved several times, the saves
are combined; the session(s) each message was found in are shown on its right. Conversations found in memory
images come from word lists in RAM (E1); the copies of one chat are combined the same way.</p>
{conv_html}
{_other_word_lists(rep["memory_other"])}

{"<h2 id='memory'>Recovered from memory images</h2><p class='muted'>A running AI keeps the conversation in RAM without a "
 "session-file header: its working memory (layer-0 V rows of the KV cache) and its word list (token IDs). These were "
 "found by scanning the whole memory image against a table computed from the model file (tokentrail/memkv.py). "
 "Nothing is found if the engine ran on the graphics card (GPU offload): its working memory was not in "
 "RAM.</p>" + "".join(_memory(m, conv_of) for m in rep["memory"]) if rep["memory"] else ""}

<h2 id="sessions">Recovered sessions</h2>
{sess_html}
<h3 id="transcripts">Transcript per session</h3>
<p class="muted">Each session on its own, with each method's result and how sure it is. E1 is exact when it
works. E2 marks every cell confident (one token), ambiguous (several possible) or duplicate (tokens with
identical memory entries); the K check recomputes the key and value for each confident cell from the model file (exact file only).</p>
{per_session or "<p>None yet.</p>"}

<h2 id="model-check">Model check</h2>
<p class="muted">Before recovery, every candidate model file is compared with the session: its shape must fit,
then layer-0 V and K are recomputed for the session's tokens. The gap is |stored − recomputed| / |stored|;
at or below the cache's noise floor (1e-4 F16, 2e-3 q8_0) means the exact file, up to 10% another file of the
same model. A memory image holds no session header, so every candidate file is run on it and the one that
rebuilds the most is kept: the model's working memory (E2) found in RAM gives a median gap the same way; word
lists (E1) alone only show that the file's vocabulary decodes them (the same family of models).</p>
{checks or "<p>None yet.</p>"}

<h2 id="keyword-hits">Keyword hits</h2>
{_keywords(rep["search"])}

<h2 id="evidence">Evidence and integrity</h2>
<h3>Evidence acquired</h3>
<table><tr><th>#</th><th>Type</th><th>File</th><th>Size</th><th>SHA-256</th><th>Acquired</th></tr>{acq}</table>
<h3>Items found in the evidence</h3>
<table><tr><th>Item</th><th>What it is</th><th>Where</th><th>Size</th><th>SHA-256</th></tr>{itm}</table>
<h3>Model used for recovery</h3>
{f"<table><tr><th>Model file</th><th>SHA-256</th></tr>{models}</table>" if models else "<p>None yet.</p>"}

<h2 id="timeline">Timeline</h2>
<p class="muted">File times (created, modified, metadata changed, last accessed) of every item found as a file,
from the evidence's file system. Windows records no metadata-change time, only the creation time. Any read sets
a file's last-access time, this tool's acquisition and earlier copies included, so it is not evidence of use. An item carved out of a disk image has them only when the image's own file system
(NTFS, ext4, FAT ...) still records the file whose data starts where the item was carved, deleted files
included; that record's created time is shown too. A memory image has no file system: it shows when the
memory was captured (from a .dmp header, else the dump file's modified time or the time the examiner gave),
the dumped process's start time when the .dmp records it, and times written in memory near a chat found
there (an API reply's "created", Ollama's "created_at", an HTTP "Date:" header), which are not verified:
nothing proves such a time belongs to that chat rather than to one next to it.</p>
{f"<table><tr><th>Time</th><th>Item</th><th>File</th><th>Event</th></tr>{tl}</table>" if tl
 else "<p>No times: no item was found as a file, the image's file system (if any) records none of the "
      "carved items, and no memory image was ingested.</p>"}

<h2 id="limits">What this report cannot show</h2>
<ul>{''.join(f'<li>{e(x)}</li>' for x in LIMITS)}</ul>

</main></body></html>
"""
