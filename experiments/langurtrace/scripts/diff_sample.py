"""Compare LangurTrace output with the authors' sample, file by file."""

import argparse
import datetime
import enum
import os
import re
from collections import Counter, defaultdict

import openpyxl

TEXT_EXTS = (".csv", ".html", ".txt")
TS_NAME = re.compile(r"\d{4}-\d\d-\d\d_\d\d-\d\d(-\d\d)?")
DATETIME = re.compile(r"\d{4}[-/]\d\d[-/]\d\d(?: - |[ T])\d\d:\d\d:\d\d(?:\.\d+)?")


class Result(enum.Enum):
    """Outcome of comparing one file pair; the value is the label printed in the tally."""

    IDENTICAL = "identical"
    SAME_CELLS = "cells identical"
    SAME_AFTER_MASK = "same after masking"
    DIFFERS = "CONTENT DIFFERS"


def index(root):
    """Map each file under root, with timestamps in its name masked, to its paths."""
    found = defaultdict(list)
    for base, _, files in os.walk(root):
        for f in sorted(files):
            p = os.path.join(base, f)
            found[TS_NAME.sub("TS", os.path.relpath(p, root))].append(p)
    return found


def name_time(path):
    """Return the timestamp in a file name to the minute, or None."""
    m = TS_NAME.search(os.path.basename(path))
    return datetime.datetime.strptime(m.group(0)[:16], "%Y-%m-%d_%H-%M") if m else None


def pair(pa, pb, shift):
    """Pair the authors' files with ours by key; return (pairs, unpaired theirs, unpaired ours).

    When a key has several files, they pair by the shifted minute in their names. That works only if
    the minute picks one file on each side. Otherwise the files stay unpaired: no guessing.
    """
    if len(pa) == 1 and len(pb) == 1:
        return [(pa[0], pb[0])], [], []
    theirs = Counter(name_time(x) for x in pa)
    ours = defaultdict(list)
    for y in pb:
        t = name_time(y)
        if t:
            ours[t + shift].append(y)
    pairs, rest_a = [], []
    for x in pa:
        t = name_time(x)
        match = ours.get(t, []) if t else []
        if theirs[t] == 1 and len(match) == 1:
            pairs.append((x, match[0]))
        else:
            rest_a.append(x)
    paired = {y for _, y in pairs}
    return pairs, rest_a, [y for y in pb if y not in paired]


def parse_dt(token):
    """Parse a date-time token in any of the formats DATETIME matches."""
    return datetime.datetime.fromisoformat(token.replace(" - ", " ").replace("/", "-"))


def read_lines(path):
    """Read a file's bytes with line endings normalised, and its lines."""
    with open(path, "rb") as f:
        data = f.read().replace(b"\r\n", b"\n")
    return data, data.decode("utf-8", "replace").split("\n")


def sheet_rows(path):
    """Read every sheet of a workbook as '|'-joined rows, with empty cells as ''."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = []
    for ws in wb.worksheets:
        for row in ws.iter_rows(values_only=True):
            rows.append(ws.title + "|" + "|".join("" if c is None else str(c) for c in row))
    return rows


def compare(a, b, shift):
    """Compare two files, allowing date-times off by exactly shift; return (Result, detail)."""
    ext = os.path.splitext(a)[1].lower()
    if ext == ".xlsx":
        la, lb = sheet_rows(a), sheet_rows(b)
        if la == lb:
            return Result.SAME_CELLS, ""
    elif ext in TEXT_EXTS:
        (ra, la), (rb, lb) = read_lines(a), read_lines(b)
        if ra == rb:
            return Result.IDENTICAL, ""
    else:
        with open(a, "rb") as fa, open(b, "rb") as fb:
            same_bytes = fa.read() == fb.read()
        return (Result.IDENTICAL, "") if same_bytes else (Result.DIFFERS, "binary")
    ma = [DATETIME.sub("<DT>", s) for s in la]
    mb = [DATETIME.sub("<DT>", s) for s in lb]
    if ma == mb:
        shifts = {
            parse_dt(x) - parse_dt(y)
            for sa, sb in zip(la, lb)
            for x, y in zip(DATETIME.findall(sa), DATETIME.findall(sb))
        }
        if shifts == {shift}:
            n = sum(len(DATETIME.findall(s)) for s in la)
            return Result.SAME_AFTER_MASK, f"{n} date-times, all shifted {shift}"
        return Result.DIFFERS, f"date-time shifts {sorted(str(s) for s in shifts)}"
    only_a, only_b = set(ma) - set(mb), set(mb) - set(ma)
    sample = next(iter(only_b), "") or next(iter(only_a), "")
    return (
        Result.DIFFERS,
        f"lines {len(la)}/{len(lb)}, only-authors {len(only_a)}, only-ours {len(only_b)}: "
        f"{sample[:90]!r}",
    )


def main():
    """Print every file pair that is not identical, then a tally."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "authors_dir", help="the authors' sample_dataset/parse/LLM application artifacts"
    )
    ap.add_argument("our_dir")
    ap.add_argument(
        "--shift-hours",
        type=float,
        default=0,
        help="authors' date-times minus ours; any other difference counts as a difference",
    )
    args = ap.parse_args()
    shift = datetime.timedelta(hours=args.shift_hours)
    a, b = index(args.authors_dir), index(args.our_dir)
    tally = {}
    only_a, only_b = [], []
    for key in sorted(set(a) | set(b)):
        pairs, rest_a, rest_b = pair(a.get(key, []), b.get(key, []), shift)
        for x, y in pairs:
            label = f"{key} [{os.path.basename(x)}]" if len(pairs) > 1 else key
            result, detail = compare(x, y, shift)
            tally[result.value] = tally.get(result.value, 0) + 1
            if result is not Result.IDENTICAL:
                print(f"{result.value:20} {label} {detail}")
        only_a += [key] * len(rest_a)
        only_b += [key] * len(rest_b)
    print("tally:", tally)
    print("only authors:", only_a)
    print("only ours:", only_b)


if __name__ == "__main__":
    main()
