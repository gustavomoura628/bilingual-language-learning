"""SQLite word database."""
import hashlib
import os
import re
import sqlite3
from datetime import datetime

DEFAULT_DB = os.environ.get(
    "BLL_DB",
    os.path.join(
        os.environ.get("XDG_DATA_HOME", os.path.expanduser("~/.local/share")),
        "bll", "bll.db",
    ),
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS words (
    id INTEGER PRIMARY KEY,
    lemma TEXT UNIQUE NOT NULL,
    reading TEXT,
    romaji TEXT,
    gloss TEXT,
    note TEXT,  -- operator override for the translator-note overlay; NULL = use
                -- the auto-generated "{romaji} = {gloss}" default
    pos TEXT,
    status TEXT NOT NULL DEFAULT 'learning',  -- learning | known | ignored
    exposures INTEGER NOT NULL DEFAULT 0,
    -- forgetting clock: cumulative JA source-tokens of content watched (across
    -- everything, in order) at this word's last injection. Content-based,
    -- NOT injection-based, so staleness is independent of vocabulary size.
    last_seen_pos INTEGER NOT NULL DEFAULT 0,
    first_seen TEXT,                 -- episode where the word was introduced
    learned_at TEXT,                 -- timestamp it consolidated (exposures>=threshold)
    learned_at_episode TEXT,         -- episode where it consolidated ("learned")
    added_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    processed_at TEXT NOT NULL,
    new_words INTEGER NOT NULL DEFAULT 0,
    replacements INTEGER NOT NULL DEFAULT 0,
    tokens INTEGER NOT NULL DEFAULT 0,  -- JA tokens this file adds to the clock
    show TEXT,                          -- series this episode belongs to
    episode_no TEXT,                    -- episode number within the show (text: "12.5", "OVA")
    uid TEXT,                           -- stable cross-DB identity (NOT the row id):
                                        -- hash(show|episode_no|name). Lets `bll merge`
                                        -- dedup already-imported episodes idempotently.
    campaign TEXT                       -- provenance: which campaign this episode came
                                        -- from (e.g. 'personal', 'shared'). NULL = local.
);
CREATE TABLE IF NOT EXISTS sightings (
    word_id INTEGER NOT NULL REFERENCES words(id),
    episode_id INTEGER NOT NULL REFERENCES episodes(id),
    occurrences INTEGER NOT NULL DEFAULT 0,
    replacements INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (word_id, episode_id)
);
CREATE TABLE IF NOT EXISTS variants (
    word_id INTEGER NOT NULL REFERENCES words(id),
    en_word TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (word_id, en_word)
);
CREATE TABLE IF NOT EXISTS align_cache (
    ja_line TEXT NOT NULL,
    en_text TEXT NOT NULL,
    lemma TEXT NOT NULL,
    en_word TEXT,  -- NULL = confirmed no-match
    PRIMARY KEY (ja_line, en_text, lemma)
);
"""


def _migrate(conn):
    """Add columns introduced after a DB was first created (SQLite CREATE
    IF NOT EXISTS won't alter existing tables)."""
    have = {r[1] for r in conn.execute("PRAGMA table_info(words)")}
    if "last_seen_pos" not in have:
        conn.execute("ALTER TABLE words ADD COLUMN last_seen_pos INTEGER "
                     "NOT NULL DEFAULT 0")
    if "note" not in have:
        conn.execute("ALTER TABLE words ADD COLUMN note TEXT")
    if "learned_at" not in have:
        conn.execute("ALTER TABLE words ADD COLUMN learned_at TEXT")
        conn.execute("ALTER TABLE words ADD COLUMN learned_at_episode TEXT")
    have = {r[1] for r in conn.execute("PRAGMA table_info(episodes)")}
    if "tokens" not in have:
        conn.execute("ALTER TABLE episodes ADD COLUMN tokens INTEGER "
                     "NOT NULL DEFAULT 0")
    if "show" not in have:
        conn.execute("ALTER TABLE episodes ADD COLUMN show TEXT")
        conn.execute("ALTER TABLE episodes ADD COLUMN episode_no TEXT")
    if "uid" not in have:
        conn.execute("ALTER TABLE episodes ADD COLUMN uid TEXT")
        conn.execute("ALTER TABLE episodes ADD COLUMN campaign TEXT")
    # Backfill on a data-condition (idempotent): also recovers a DB whose columns
    # exist but were never populated. Cheap no-op once everything is stamped.
    if conn.execute("SELECT 1 FROM episodes WHERE episode_no IS NULL "
                    "LIMIT 1").fetchone():
        _backfill_episode_meta(conn)
    if conn.execute("SELECT 1 FROM episodes WHERE uid IS NULL "
                    "LIMIT 1").fetchone():
        _backfill_uid(conn)
    if conn.execute("SELECT 1 FROM words WHERE learned_at IS NULL "
                    "AND exposures>=10 LIMIT 1").fetchone():
        _backfill_learned(conn)


def _backfill_episode_meta(conn):
    """Parse an episode number out of each episode's filename that doesn't have
    one yet (e.g. e04.ja.srt -> "04"). Show is left for the operator to set."""
    for ep in conn.execute("SELECT id, name FROM episodes WHERE episode_no IS NULL"):
        m = re.search(r"(?:e|ep|episode|\bx)\s*0*(\d+)", ep["name"], re.I) \
            or re.search(r"\b0*(\d{1,3})\b", ep["name"])
        if m:
            conn.execute("UPDATE episodes SET episode_no=? WHERE id=?",
                         (m.group(1), ep["id"]))


def content_uid(text):
    """Stable episode identity derived from its actual subtitle CONTENT (the EN
    text). Robust where label-based identity is not: different seasons reuse the
    same episode numbers / filenames (a show's Season 1 e01 vs its Season 2 e01)
    and would otherwise collide, breaking `bll merge` (it would dedup distinct
    episodes).
    Same content -> same uid across re-processing; different content -> different
    uid, regardless of how the file is named or numbered."""
    norm = re.sub(r"\s+", " ", text or "").strip()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


def episode_uid(show, episode_no, name):
    """Fallback label-based identity, used only when no subtitle content is
    available to hash (prefer content_uid). Independent of the row id (which is
    DB-local and gets reassigned on merge)."""
    raw = f"{show or ''}|{episode_no or ''}|{name or ''}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _backfill_uid(conn):
    """Stamp a uid on every episode that predates the column."""
    for ep in conn.execute(
            "SELECT id, name, show, episode_no FROM episodes WHERE uid IS NULL"):
        conn.execute(
            "UPDATE episodes SET uid=? WHERE id=?",
            (episode_uid(ep["show"], ep["episode_no"], ep["name"]), ep["id"]))


def _backfill_learned(conn, threshold=10):
    """One-time: replay the sightings history in episode order and stamp each
    word's learned_at at the episode where its cumulative injections first
    reached the (default) learning threshold."""
    eps = list(conn.execute(
        "SELECT id, name, processed_at FROM episodes ORDER BY id"))
    for w in conn.execute("SELECT id FROM words"):
        cum = 0
        for ep in eps:
            s = conn.execute(
                "SELECT replacements FROM sightings WHERE word_id=? AND episode_id=?",
                (w["id"], ep["id"])).fetchone()
            if s:
                cum += s["replacements"]
            if cum >= threshold:
                conn.execute(
                    "UPDATE words SET learned_at=?, learned_at_episode=? WHERE id=?",
                    (ep["processed_at"], ep["name"], w["id"]))
                break


def connect(path=None):
    path = path or DEFAULT_DB
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    _migrate(conn)
    conn.commit()   # persist schema migrations + one-time backfills
    return conn


def clock(conn):
    """Current global forgetting clock: total JA tokens of content processed
    so far (== position before the next file is added)."""
    return conn.execute("SELECT COALESCE(SUM(tokens),0) FROM episodes").fetchone()[0]


def backup(path=None, keep=10):
    """Snapshot the DB file before a mutating run (the DB holds the user's
    learning history). Rotates the `keep` most recent snapshots
    in a backups/ dir next to the DB. No-op if the DB doesn't exist yet."""
    import shutil
    path = path or DEFAULT_DB
    if not os.path.exists(path):
        return None
    bdir = os.path.join(os.path.dirname(os.path.abspath(path)), "backups")
    os.makedirs(bdir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = os.path.join(bdir, f"{os.path.basename(path)}.{ts}")
    shutil.copy2(path, dest)
    snaps = sorted(
        f for f in os.listdir(bdir)
        if f.startswith(os.path.basename(path) + ".")
    )
    for old in snaps[:-keep]:
        os.remove(os.path.join(bdir, old))
    return dest


def all_words(conn):
    """lemma -> row for every word in the DB."""
    return {r["lemma"]: r for r in conn.execute("SELECT * FROM words")}


def add_episode(conn, name, new_words, replacements, tokens=0,
                show=None, episode_no=None, campaign=None, uid=None):
    # Prefer a content-derived uid (passed by the caller, which has the EN
    # subtitle text); fall back to the label-based identity only if absent.
    uid = uid or episode_uid(show, episode_no, name)
    cur = conn.execute(
        "INSERT INTO episodes (name, processed_at, new_words, replacements, "
        "tokens, show, episode_no, uid, campaign) VALUES (?,?,?,?,?,?,?,?,?)",
        (name, datetime.now().isoformat(timespec="seconds"), new_words,
         replacements, tokens, show, episode_no, uid, campaign),
    )
    return cur.lastrowid


def stamp_learned(conn, word_id, episode_name, threshold):
    """Record when a word consolidates: the first time its lifetime exposures
    reach the learning threshold, stamp the episode it happened in. Idempotent -
    only stamps once (learned_at stays NULL until then)."""
    row = conn.execute(
        "SELECT exposures, learned_at FROM words WHERE id=?", (word_id,)).fetchone()
    if row and row["learned_at"] is None and row["exposures"] >= threshold:
        conn.execute(
            "UPDATE words SET learned_at=?, learned_at_episode=? WHERE id=?",
            (datetime.now().isoformat(timespec="seconds"), episode_name, word_id))


def touch_last_seen(conn, word_id, pos):
    """Mark a word as last injected at clock position `pos` (recency tracking)."""
    conn.execute("UPDATE words SET last_seen_pos=? WHERE id=?", (pos, word_id))


def upsert_word(conn, lemma, reading, romaji, gloss, pos, episode_name):
    row = conn.execute("SELECT id FROM words WHERE lemma=?", (lemma,)).fetchone()
    if row:
        if gloss:  # latest canonical gloss wins (sense-rotation may improve it)
            conn.execute("UPDATE words SET gloss=? WHERE id=?", (gloss, row["id"]))
        return row["id"]
    cur = conn.execute(
        "INSERT INTO words (lemma, reading, romaji, gloss, pos, first_seen, added_at) "
        "VALUES (?,?,?,?,?,?,?)",
        (lemma, reading, romaji, gloss, pos, episode_name,
         datetime.now().isoformat(timespec="seconds")),
    )
    return cur.lastrowid


def record_sighting(conn, word_id, episode_id, occurrences, replacements):
    conn.execute(
        "INSERT INTO sightings (word_id, episode_id, occurrences, replacements) "
        "VALUES (?,?,?,?) "
        "ON CONFLICT(word_id, episode_id) DO UPDATE SET "
        "occurrences=occurrences+excluded.occurrences, "
        "replacements=replacements+excluded.replacements",
        (word_id, episode_id, occurrences, replacements),
    )
    conn.execute(
        "UPDATE words SET exposures = exposures + ? WHERE id=?",
        (replacements, word_id),
    )


def record_variant(conn, word_id, en_word):
    """Remember which EN word an injection replaced (variant history)."""
    conn.execute(
        "INSERT INTO variants (word_id, en_word, count) VALUES (?,?,1) "
        "ON CONFLICT(word_id, en_word) DO UPDATE SET count=count+1",
        (word_id, en_word),
    )


def word_variants(conn, word_id):
    """en_word -> count from the variant history."""
    return {r["en_word"]: r["count"] for r in conn.execute(
        "SELECT en_word, count FROM variants WHERE word_id=?", (word_id,))}


def cache_get(conn, ja_line, en_text, lemma):
    """Returns the cached row (en_word may be NULL = confirmed
    no-match) or None if this triple was never judged."""
    return conn.execute(
        "SELECT en_word FROM align_cache WHERE ja_line=? AND en_text=? AND lemma=?",
        (ja_line, en_text, lemma),
    ).fetchone()


def cache_put(conn, ja_line, en_text, lemma, en_word):
    conn.execute(
        "INSERT OR REPLACE INTO align_cache (ja_line, en_text, lemma, en_word) "
        "VALUES (?,?,?,?)",
        (ja_line, en_text, lemma, en_word),
    )


def set_status(conn, lemma, status):
    cur = conn.execute("UPDATE words SET status=? WHERE lemma=?", (status, lemma))
    return cur.rowcount


def set_note(conn, lemma, note):
    """Set (or clear, with note=None) the operator's translator-note override
    for a word. Returns rowcount (0 = lemma not in DB)."""
    cur = conn.execute("UPDATE words SET note=? WHERE lemma=?", (note, lemma))
    return cur.rowcount


def reset_progress(conn, lemma):
    """Zero a word's learning progress: exposures -> 0 and clear the
    consolidation stamps, so when it is re-selected it re-enters as genuinely
    new and must re-earn its threshold (the reading/notes return). The
    `sightings` history is intentionally left intact -- it is the immutable
    record of past injections; `exposures` is the resettable progress counter,
    so the two legitimately diverge after a reset. Returns rowcount."""
    cur = conn.execute(
        "UPDATE words SET exposures=0, learned_at=NULL, learned_at_episode=NULL "
        "WHERE lemma=?", (lemma,))
    return cur.rowcount


def merge_db(dst_conn, src_path, campaign=None):
    """Merge another campaign's vocabulary into `dst_conn` (one-way: src is
    read-only). Incremental and idempotent across repeated merges of the same
    two campaigns (e.g. import a show's Season 1 now, Season 2 later).

    Model -- sightings are keyed by a stable episode `uid`, so each episode is
    ingested exactly once, ever:
      * episodes: import only those whose uid isn't already present.
      * exposures: ADD the replacements of the newly-imported episodes only
        (never recompute -- the canon's `exposures` is an authoritative counter
        that legitimately diverges from sum(sightings) after re-processing).
      * recency: shift every pre-existing word's last_seen_pos by the imported
        token block (preserves each word's exact forgetting gap -- no jolt),
        then place words injected in the new block by MAX(pos, block position),
        so freshly-seen words read recent and block-start words read stale.
      * variants: max per (lemma, en_word) -- idempotent tier-matcher evidence.
      * align_cache: INSERT OR IGNORE -- content-addressed, naturally idempotent.

    Does NOT commit; the caller commits (or rolls back for a dry run). Returns a
    stats dict.
    """
    import shutil
    import tempfile

    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    shutil.copy2(src_path, tmp.name)
    src = connect(tmp.name)  # migrates the throwaway copy: uid/columns guaranteed
    try:
        m_old = clock(dst_conn)
        existing_uids = {r["uid"] for r in
                         dst_conn.execute("SELECT uid FROM episodes")}
        # Snapshot target words BEFORE we insert any -- these are the ones whose
        # recency must be shifted to stay jolt-free.
        dst_words = {r["lemma"]: r for r in
                     dst_conn.execute("SELECT * FROM words")}
        pre_existing_wids = {r["id"] for r in dst_words.values()}

        # --- 1. import new episodes (dedup by uid, real watch order) ----------
        ep_id_map = {}        # src episode id -> new dst episode id
        imported = []         # src episode rows actually imported (in order)
        skipped = 0
        block_tokens = 0
        for ep in src.execute(
                "SELECT * FROM episodes ORDER BY processed_at, id"):
            if ep["uid"] in existing_uids:
                skipped += 1
                continue
            new_id = dst_conn.execute(
                "INSERT INTO episodes (name, processed_at, new_words, "
                "replacements, tokens, show, episode_no, uid, campaign) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (ep["name"], ep["processed_at"], ep["new_words"],
                 ep["replacements"], ep["tokens"], ep["show"], ep["episode_no"],
                 ep["uid"], campaign or ep["campaign"])).lastrowid
            ep_id_map[ep["id"]] = new_id
            imported.append(ep)
            existing_uids.add(ep["uid"])
            block_tokens += ep["tokens"] or 0

        # --- 2. ensure every source word exists in the target ----------------
        word_id_map = {}      # src word id -> dst word id (via lemma)
        new_words = 0
        for sw in src.execute("SELECT * FROM words"):
            row = dst_words.get(sw["lemma"])
            if row:
                wid = row["id"]
                # fill only fields the target is missing; never clobber its own.
                dst_conn.execute(
                    "UPDATE words SET reading=COALESCE(reading,?), "
                    "romaji=COALESCE(romaji,?), gloss=COALESCE(gloss,?), "
                    "pos=COALESCE(pos,?) WHERE id=?",
                    (sw["reading"], sw["romaji"], sw["gloss"], sw["pos"], wid))
            else:
                wid = dst_conn.execute(
                    "INSERT INTO words (lemma, reading, romaji, gloss, note, "
                    "pos, status, exposures, last_seen_pos, first_seen, "
                    "learned_at, learned_at_episode, added_at) "
                    "VALUES (?,?,?,?,?,?,?,0,0,?,?,?,?)",
                    (sw["lemma"], sw["reading"], sw["romaji"], sw["gloss"],
                     sw["note"], sw["pos"], sw["status"], sw["first_seen"],
                     sw["learned_at"], sw["learned_at_episode"],
                     sw["added_at"])).lastrowid
                new_words += 1
            word_id_map[sw["id"]] = wid

        # --- 3. sightings for the imported episodes; accumulate exposure delta
        exp_delta = {}        # dst wid -> replacements added this merge
        for ep in imported:
            new_ep_id = ep_id_map[ep["id"]]
            for s in src.execute(
                    "SELECT * FROM sightings WHERE episode_id=?", (ep["id"],)):
                wid = word_id_map.get(s["word_id"])
                if wid is None:
                    continue
                dst_conn.execute(
                    "INSERT INTO sightings (word_id, episode_id, occurrences, "
                    "replacements) VALUES (?,?,?,?) "
                    "ON CONFLICT(word_id, episode_id) DO UPDATE SET "
                    "occurrences=excluded.occurrences, "
                    "replacements=excluded.replacements",
                    (wid, new_ep_id, s["occurrences"], s["replacements"]))
                exp_delta[wid] = exp_delta.get(wid, 0) + (s["replacements"] or 0)
        for wid, d in exp_delta.items():
            dst_conn.execute(
                "UPDATE words SET exposures = exposures + ? WHERE id=?", (d, wid))

        # --- 4. variants (max-merge) + align_cache (insert-or-ignore) --------
        for v in src.execute("SELECT * FROM variants"):
            wid = word_id_map.get(v["word_id"])
            if wid is None:
                continue
            dst_conn.execute(
                "INSERT INTO variants (word_id, en_word, count) VALUES (?,?,?) "
                "ON CONFLICT(word_id, en_word) DO UPDATE SET "
                "count=MAX(count, excluded.count)",
                (wid, v["en_word"], v["count"]))
        cache_added = 0
        for c in src.execute("SELECT * FROM align_cache"):
            cur = dst_conn.execute(
                "INSERT OR IGNORE INTO align_cache (ja_line, en_text, lemma, "
                "en_word) VALUES (?,?,?,?)",
                (c["ja_line"], c["en_text"], c["lemma"], c["en_word"]))
            cache_added += cur.rowcount

        # --- 5. recency: shift pre-existing words, then place block words ----
        if block_tokens and pre_existing_wids:
            dst_conn.execute(
                "UPDATE words SET last_seen_pos = last_seen_pos + ? "
                "WHERE id IN (%s)" % ",".join("?" * len(pre_existing_wids)),
                (block_tokens, *pre_existing_wids))
        running = m_old
        for ep in imported:  # processed_at order -> running clock within block
            running += ep["tokens"] or 0
            new_ep_id = ep_id_map[ep["id"]]
            for s in dst_conn.execute(
                    "SELECT word_id FROM sightings "
                    "WHERE episode_id=? AND replacements>0", (new_ep_id,)):
                dst_conn.execute(
                    "UPDATE words SET last_seen_pos = MAX(last_seen_pos, ?) "
                    "WHERE id=?", (running, s["word_id"]))

        shared = []
        for lemma, row in dst_words.items():
            wid = row["id"]
            if wid in exp_delta:
                shared.append((lemma, row["exposures"],
                               row["exposures"] + exp_delta[wid]))
        return {
            "episodes_imported": len(imported),
            "episodes_skipped": skipped,
            "block_tokens": block_tokens,
            "words_new": new_words,
            "words_touched": len(shared),
            "exposures_added": sum(exp_delta.values()),
            "cache_added": cache_added,
            "clock_before": m_old,
            "clock_after": m_old + block_tokens,
            "shared": sorted(shared, key=lambda t: t[2] - t[1], reverse=True),
        }
    finally:
        src.close()
        os.remove(tmp.name)
