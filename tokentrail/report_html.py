"""Examiner report as one self-contained HTML file, written for readers who do not know KV caches.

build() collects the case into a dict; render() turns it into HTML. Conversations are merged
across slots: a later save of the same chat contains the earlier turns, so a slot whose messages
are a prefix of another's belongs to the same conversation.
"""

import datetime as _dt
import html
import os
import re

from tokentrail import VERSION
from tokentrail.case import Case, utc_now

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
    "Rebuilding words from the model's working memory (method 2) has been validated only for Qwen3 4B "
    "Thinking 2507 (Q4_K_M) on llama.cpp build b11793.",
    "Not checked yet: keyword search, comparison with the chat application's own history to detect "
    "deleted chats, application-specific formats of Ollama and LM Studio, and recovery of deleted files "
    "from file-system records (deleted sessions are found in raw images by signature only).",
]

GLOSSARY = [
    ("Token", "A word or piece of a word. Language models read and write text as tokens."),
    ("Session / slot file", "A file in which the llama.cpp engine saves a conversation so it can resume "
     "it later. It holds the tokens of the conversation and the model's working memory for them."),
    ("KV cache (working memory)", "Numbers the model computes for every token it has read or written. "
     "They stay in memory while the conversation is open, so they are a trace of the conversation."),
    ("Context window", "How much of a conversation the model can hold at once. Older parts fall out."),
    ("Model file (GGUF)", "The language model itself. Needed to turn tokens back into words."),
    ("SHA-256 hash", "A fingerprint of a file. If a single byte changes, the fingerprint changes, so a "
     "matching hash shows the evidence was not altered."),
    ("tokens[]", "The list of word numbers (token IDs) at the start of a session file. E1 reads it."),
    ("Layer 0", "The first of the model's many processing stages. Its memory entries depend only on "
     "the word and its position, which is why E2 can work out the word from them."),
    ("Carved", "Found inside a disk or memory image by recognising the start of a session file, rather "
     "than as a normal file. This also finds deleted sessions that were not yet overwritten."),
]

METHOD = {
    "e1": ("E1, read from the saved word list", "exact"),
    "e2": ("E2, rebuilt from the model's working memory", "uncertain words are marked"),
}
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


# --------------------------------------------------------------------------- merge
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


# --------------------------------------------------------------------------- build
def build(case: Case) -> dict:
    """Collect everything the report shows."""
    intact, broken = case.verify_log()
    recovered = case.recovered()
    items = case.items()
    convs = merge(recovered)
    timeline = []
    for it in items:
        for k, what in (("mtime", "last modified"), ("ctime", "metadata changed"), ("atime", "last opened")):
            if it.get(k) is not None:
                timeline.append((it[k], f"{os.path.basename(it['source'])} {what}", "file system"))
    for x in case.actions():
        epoch = _dt.datetime.strptime(x["utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc).timestamp()
        label = {"case_created": "Case opened", "ingest": "Evidence acquired", "recover": "Recovery run",
                 "report": "Report generated"}.get(x["action"], x["action"])
        timeline.append((epoch, f"{label} by {x['user']} on {x['host']}", "examiner activity"))
    timeline.sort()
    return {"case": case.meta(), "generated_utc": utc_now(), "log_intact": intact, "log_broken_at": broken,
            "actions": case.actions(), "ingests": case.manifests(), "items": items,
            "recovered": recovered, "conversations": convs, "timeline": timeline}


# --------------------------------------------------------------------------- render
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
    head = (f"<h3>Conversation {n}</h3><p class='meta'>{nu} user message{'s' * (nu != 1)}, "
            f"{na} assistant repl{'ies' if na != 1 else 'y'}. {how} ({note}). Found in "
            f"{len(srcs)} saved session(s): {', '.join(html.escape(s['item']) for s in srcs)}. "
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
        return f"✔ {x['n_tokens']} tokens, {n_msg} message(s){cut}"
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
        return f"✔ {x['n_tokens']} tokens, {n_msg} message(s){cut}"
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


def render(rep: dict) -> str:
    """Return the report as HTML."""
    c, convs, rec = rep["case"], rep["conversations"], rep["recovered"]
    ok = [r for r in rec if r["status"] == "ok"]
    failed = [r for r in rec if r["status"] != "ok"]
    slots = [it for it in rep["items"] if it["kind"] in ("llama_slot", "llama_session")]
    unsure = sum(_uncertain(r["turns"]) for r in ok)
    unchanged = all(g.get("input_unchanged") is not False for g in rep["ingests"]) and \
        all(r.get("hash_verified") for r in rec)
    e = html.escape

    sources = "; ".join(f"{e(g.get('evidence_type') or g['mode'])} <code>{e(os.path.basename(g['input']))}</code>"
                        for g in rep["ingests"]) or "no evidence yet"
    summary = [
        f"Evidence examined: {sources}.",
        f"{len(slots)} saved conversation session(s) were found"
        + (f", {sum(1 for s in slots if s['discovered_via'] == 'carved')} of them inside a disk or memory image."
           if slots else "."),
        f"{len(ok)} session(s) were recovered, which together make up <b>{len(convs)} distinct "
        f"conversation(s)</b>." if rec else "No recovery has been run yet.",
    ]
    if unsure:
        summary.append(f"{unsure} word(s) could not be determined with certainty; they are highlighted "
                       "<mark class='unsure'>[like this?]</mark>. Hover over one for details.")
    if failed:
        summary.append(f"{len(failed)} session(s) could not be recovered (see Recovered sessions).")
    checked = [r for r in ok if r.get("comparison")]
    flagged = [r for r in checked if r["comparison"]["disagree"]]
    if flagged:
        summary.append(f"<b class='bad'>In {len(flagged)} session(s) E1 (the saved word list) and E2 (the "
                       "model's memory) do not agree</b>: see Possible tampering.")
    warned = [r for r in ok if ((r.get("model") or {}).get("check") or {}).get("warning")]
    if warned:
        summary.append(f"<b class='bad'>{len(warned)} session(s) were recovered with a model file that is not "
                       "confirmed as the exact file</b>: see Recovered sessions.")

    def badge(good, yes, no):
        return f"<li class='{'good' if good else 'bad'}'>{'✔' if good else '✘'} {yes if good else no}</li>"

    badges = (badge(unchanged, "The evidence was not changed between acquisition and analysis.",
                    "A hash check failed: some evidence changed after it was acquired.")
              + badge(rep["log_intact"], "The examiner's activity log has not been edited.",
                      f"The activity log was edited (entry {rep['log_broken_at']} does not match).")
              + (badge(not flagged, f"E1 and E2 agree word for word ({len(checked)} session(s) with both).",
                       f"E1 and E2 disagree in {len(flagged)} session(s).") if checked else ""))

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
    used = sorted({(r["model"]["path"], r["model"]["sha256"]) for r in ok})
    models = "".join(f"<tr><td><code>{e(p)}</code></td><td><code class='hash'>{e(s)}</code></td></tr>"
                     for p, s in used)

    tl = "".join(f"<tr><td>{_when(t)}</td><td>{e(what)}</td><td>{e(src)}</td></tr>"
                 for t, what, src in rep["timeline"])
    acts = "".join(f"<tr><td>{_when(x['utc'])}</td><td>{e(x['action'])}</td><td>{e(x['user'])}@{e(x['host'])}</td>"
                   f"<td><code class='hash'>{e(x['prev_sha256'][:16])}…</code></td></tr>" for x in rep["actions"])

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
h1 {{ font-size:1.6rem; margin:0 0 4px }} h2 {{ margin-top:2.2rem; border-bottom:1px solid var(--line); padding-bottom:4px }}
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
<h1>TokenTrail examiner report</h1>
<p class="meta">Case <b>{e(c['case_id'])}</b> · Examiner <b>{e(c['examiner'])}</b> · case opened {_when(c['created_utc'])}
 · report generated {_when(rep['generated_utc'])} · TokenTrail {e(VERSION)}</p>

<h2>Summary</h2>
<div class="card"><p>{'</p><p>'.join(summary)}</p><ul class="badges">{badges}</ul></div>

<h2>How was this recovered?</h2>
<div class="card"><p>Local AI chat programs (here: the llama.cpp engine) can save the conversation they are working
on to a <i>session file</i>. The file starts with a short header, then <b>tokens[]</b>, the list of words (as
numbers) in the conversation, then the model's working memory (the <b>KV cache</b>) for every processing layer.
TokenTrail finds these files in the evidence, also inside disk and memory images, and turns them back into text
with the same language model that produced them. It uses <b>two separate methods</b>, each reading a different
copy of the conversation, so either works without the other; where both work, they are compared.</p><ul>
<li><b>Model check first:</b> the tool confirms which model file made each session by recomputing a sample of its
memory entries from the file, and refuses a file that did not make it.</li>
<li><b>{METHOD['e1'][0]}:</b> reads only tokens[] (a few KB at the start of the file) and looks each number up in
the model's vocabulary. Simple and exact, but it depends on tokens[] being present and untouched: if it is
missing, E1 has nothing; if it was edited, E1 reads the edit.</li>
<li><b>{METHOD['e2'][0]}:</b> ignores tokens[]. It reads only the first layer of the working memory (a few percent
of the file) and works out each word by looking it up in a table computed from the model file; nothing is
generated by the model. It works on damaged files and when tokens[] is missing or edited. A few words can give
near-identical memory entries; those are highlighted.</li>
<li><b>E1 vs E2:</b> where both work, they are compared word by word. A word where they disagree means tokens[] was
changed after the model read it.</li>
</ul><p>The evidence is only ever opened for reading, and its fingerprint (SHA-256) is checked before every
recovery.</p></div>

{f"<h2>Possible tampering</h2><p>In these sessions E1 (the saved word list, tokens[]) says something different "
   "from E2 (the model's working memory) at the positions below. The working memory is what the model actually processed."
   f"</p>{tamper}" if tamper else ""}

<h2>Fully reconstructed conversations</h2>
<p class="muted">Each conversation is shown once, in order. When the same chat was saved several times, the saves
are combined; the session(s) each message was found in are shown on its right.</p>
{conv_html}

<h2>Recovered sessions</h2>
{sess_html}

<h2>Evidence and integrity</h2>
<h3>Evidence acquired</h3>
<table><tr><th>#</th><th>Type</th><th>File</th><th>Size</th><th>SHA-256</th><th>Acquired</th></tr>{acq}</table>
<h3>Items found in the evidence</h3>
<table><tr><th>Item</th><th>What it is</th><th>Where</th><th>Size</th><th>SHA-256</th></tr>{itm}</table>
<h3>Model used for recovery</h3>
{f"<table><tr><th>Model file</th><th>SHA-256</th></tr>{models}</table>" if models else "<p>None yet.</p>"}

<h2>Timeline</h2>
<p class="muted">File times come from the evidence's file system; examiner activity from this case's log.</p>
<table><tr><th>Time</th><th>Event</th><th>Source</th></tr>{tl}</table>

<h2>What this report cannot show</h2>
<ul>{''.join(f'<li>{e(x)}</li>' for x in LIMITS)}</ul>

<h2>Glossary</h2>
<dl>{''.join(f'<dt>{e(k)}</dt><dd>{e(v)}</dd>' for k, v in GLOSSARY)}</dl>

<h2>Appendix: examiner activity log</h2>
<p class="muted">Each entry carries the fingerprint of the entry before it, so any later edit is detected.</p>
<table><tr><th>Time</th><th>Action</th><th>By</th><th>Previous entry SHA-256</th></tr>{acts}</table>
</main></body></html>
"""
