"""dbreal_dyn.py v0.1 (pdep PDEP203.2, 12-02 PST, Claude Code; VR200 internal). TEST ONLY: the DBREAL tail through Dynamo.

Why: a Dynamo 1.6 frontend hands the decode worker a fresh rid (uuid4().hex, decode_handler.py l.653 / l.776) and returns no
meta_info, so the D-B FORCE_TAG hook (dp_land_move_glue.py: moves only rids that contain the tag) and read_dbreal.py (reads
spec_verify_ct per rid) cannot see dbreal_client's requests. Dynamo does pass the OpenAI 'seed' to SGLang as
sampling_params['sampling_seed'] (decode_handler.py l.231-233) and returns the chunk's engine_data to the client as
nvext.engine_data when the request lists "engine_data" in nvext.extra_fields (decode_handler.py l.1089-1142; frontend
extensions.rs l.734-790, merge l.660-695).

What: Engine.async_generate (decode server) calls remap() before it builds GenerateReqInput and wrap() on the generator.
remap() acts only when ALL of these hold, and otherwise returns its inputs unchanged (the same objects, no wrap):
  - SGLANG_DP_LAND_MOVE_FORCE is truthy and SGLANG_DP_LAND_MOVE_FORCE_TAG is non-empty (parsed as dp_land_move.py does);
    these are the DBREAL tail's existing words, never set in a dry or a scored window;
  - sampling_params is a dict whose sampling_seed is an int in [SEED_BASE, SEED_BASE + 4 * MAX_I) with copy slot < 3.
Then seed = SEED_BASE + 4 * i + c (c: 0 M, 1 U1, 2 U2) names the request f"dbreal-{i:04d}-{copy}" plus the tag for copy M
(the rid dbreal_client v0.1 sent), the seed is dropped from a copy of sampling_params, and the finished chunk gets
engine_data['dbreal'] = {rid (meta_info id), spec_verify_ct, spec_accept_length, completion_tokens (those present),
finish_reason}.
"""
import logging
import os

logger = logging.getLogger(__name__)

SEED_BASE = 1_734_000_000  # < 2**31 so no int32 cast on any path can wrap it; = dbreal_client.py SEED_BASE
MAX_I = 100_000
COPIES = ("M", "U1", "U2")
PREFIX = "dbreal"
KEYS = ("spec_verify_ct", "spec_accept_length", "completion_tokens")

_tag = None


def _reset():
    """Tests only: re-read the words."""
    global _tag
    _tag = None


def active_tag():
    """The move tag when the DBREAL words are on, else ''. Cached: the words are fixed for a server's life."""
    global _tag
    if _tag is None:
        force = os.environ.get("SGLANG_DP_LAND_MOVE_FORCE", "").strip() not in ("", "0")
        tag = os.environ.get("SGLANG_DP_LAND_MOVE_FORCE_TAG", "").strip()
        _tag = tag if (force and tag) else ""
    return _tag


def decode_seed(seed):
    """(i, copy) for a DBREAL seed, else None."""
    if type(seed) is not int:  # bool and float excluded
        return None
    k = seed - SEED_BASE
    if k < 0 or k >= 4 * MAX_I:
        return None
    i, c = divmod(k, 4)
    if c >= len(COPIES):
        return None
    return i, COPIES[c]


def name_of(i, copy, tag):
    return f"{PREFIX}-{i:04d}-{copy}" + (tag if copy == "M" else "")


def remap(rid, sampling_params):
    """-> (rid, sampling_params, info). info is None when inactive; then rid and sampling_params are the inputs themselves."""
    tag = active_tag()
    if not tag or not isinstance(sampling_params, dict) or not (rid is None or isinstance(rid, str)):
        return rid, sampling_params, None
    ic = decode_seed(sampling_params.get("sampling_seed"))
    if ic is None:
        return rid, sampling_params, None
    name = name_of(ic[0], ic[1], tag)
    sp = {k: v for k, v in sampling_params.items() if k != "sampling_seed"}
    logger.info("DBREAL dyn: rid %s -> %s", rid, name)
    return name, sp, {"name": name, "orig": rid}


async def wrap(gen, info):
    """Pass every chunk through; on the finished chunk add engine_data['dbreal']."""
    try:
        async for chunk in gen:
            mi = chunk.get("meta_info") if isinstance(chunk, dict) else None
            fr = mi.get("finish_reason") if isinstance(mi, dict) else None
            if fr:
                d = {"rid": mi.get("id")}
                for k in KEYS:
                    if k in mi:
                        d[k] = mi[k]
                d["finish_reason"] = fr.get("type") if isinstance(fr, dict) else str(fr)
                ed = dict(chunk.get("engine_data") or {})
                ed["dbreal"] = d
                chunk["engine_data"] = ed
                logger.info("DBREAL dyn: fin %s vct %s ct %s", d["rid"], d.get("spec_verify_ct"), d.get("completion_tokens"))
            yield chunk
    finally:
        await gen.aclose()
