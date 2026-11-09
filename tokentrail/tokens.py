"""Turn the int32 words after a slot header into token ids (standard library only).

extract.py reads the words as a plain token list. llama-server (b11793) writes a packed
server_tokens blob there instead; layout in poc/src/parse_state.py:
  i32 -1 | u32 version (1) | u32 n | i32 ids[n] | u32 n_media | u32 media_start[n_media] | ...
"""

LLAMA_TOKEN_NULL = -1


def unpack(words: list[int], partial: bool = False) -> dict:
    """Return {format, ids, n_media} for the stored words.

    With partial (the words were cut short), a packed list keeps the ids that are there.
    """
    if not words or words[0] != LLAMA_TOKEN_NULL:
        return {"format": "plain", "ids": list(words), "n_media": 0}
    if len(words) < 3:
        if partial:
            return {"format": "server_tokens", "ids": [], "n_media": 0}
        raise ValueError("server_tokens blob shorter than its header")
    ver, n = words[1] & 0xFFFFFFFF, words[2] & 0xFFFFFFFF
    if ver != 1:
        raise ValueError(f"unsupported server_tokens version {ver}")
    if 3 + n > len(words) and not partial:
        raise ValueError(f"server_tokens claims {n} ids but only {len(words) - 3} words follow")
    n_media = words[3 + n] & 0xFFFFFFFF if 3 + n < len(words) else 0
    return {"format": f"server_tokens_v{ver}", "ids": list(words[3 : 3 + n]), "n_media": n_media}
