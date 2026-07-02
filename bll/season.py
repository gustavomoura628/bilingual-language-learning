"""Oracle-based season planner.

The per-episode greedy selector picks new words using a *proxy* lookahead
(injectable_counts) — a model-free estimate that systematically overcounts the
function-word/compound class (手/今/時間…), so it introduces words that never
consolidate and orphan a learning slot. Knowing the *exact* future injections up
front fixes selection at the root.

This module:
  1. builds the season ORACLE — the true per-word, per-episode injectable
     trajectory, by aligning every candidate across the whole season (warming
     the align cache so the later render does zero extra model work), and
  2. solves the optimal INTRODUCTION SCHEDULE on that oracle with CP-SAT
     (K-machine job-interval throughput maximisation: choose when to introduce
     each word, <= max_active unconsolidated at once, maximise words that reach
     the consolidation threshold by season end).

In testing, per-episode greedy selection consolidates markedly fewer words per
season than greedy run on the oracle, and CP-SAT on the oracle a little more
again. The big lever is the oracle; the solver is the cheap garnish on top.
"""
from ortools.sat.python import cp_model


def _consolidation_ep(traj, t, n_eps, threshold):
    """0-based episode index at which a word introduced at episode `t`
    accumulates `threshold` injectable exposures, or None if it never does
    within the (known) season."""
    cum = 0
    for e in range(t, n_eps):
        cum += traj[e]
        if cum >= threshold:
            return e
    return None


def solve_schedule(traj, n_eps, max_active=2, threshold=10, exclude=None,
                   carried=None, time_limit=30.0):
    """Optimal introduction schedule on the oracle trajectory.

    traj:    {lemma: [injectable count per episode]} of length n_eps. Pass the
             FULL oracle (including already-known + carried words) so their
             trajectories are available; use `exclude`/`carried` to control which
             are introducible.
    exclude: lemmas already known/consolidated -- never introduced, never occupy
             a slot.
    carried: {lemma: remaining_exposures_to_threshold} for words still being
             learned -- occupy a slot from episode 0 until they consolidate
             (their real trajectory in `traj` decides when).
    Returns (schedule, stats): schedule = {ep_index0: [lemmas to introduce]};
    stats = {"consolidated": n, "status": str}.
    """
    exclude = exclude or set()
    carried = carried or {}
    m = cp_model.CpModel()
    opts = {}   # lemma -> [(t, c, var)]
    for lemma, tr in traj.items():
        if lemma in carried or lemma in exclude:
            continue  # not introducible (carried handled below; excluded = known)
        for t in range(n_eps):
            if tr[t] <= 0:                      # introduce only where it appears
                continue
            c = _consolidation_ep(tr, t, n_eps, threshold)
            if c is not None:
                v = m.NewBoolVar(f"{lemma}@{t}")
                opts.setdefault(lemma, []).append((t, c, v))
    # learn each word at most once
    for lst in opts.values():
        m.Add(sum(v for _, _, v in lst) <= 1)
    # carried words occupy a slot from ep0 until they consolidate
    carried_busy = {}   # ep -> count of carried words still learning then
    for lemma, remaining in carried.items():
        tr = traj.get(lemma, [0] * n_eps)
        c = _consolidation_ep(tr, 0, n_eps, max(1, remaining))
        end = c if c is not None else n_eps - 1
        for e in range(0, end + 1):
            carried_busy[e] = carried_busy.get(e, 0) + 1
    # capacity: at most max_active unconsolidated at any episode
    for e in range(n_eps):
        busy = [v for lst in opts.values() for (t, c, v) in lst if t <= e <= c]
        if busy:
            m.Add(sum(busy) <= max_active - carried_busy.get(e, 0))
    m.Maximize(sum(v for lst in opts.values() for _, _, v in lst))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    status = solver.Solve(m)
    schedule, n = {}, 0
    for lemma, lst in opts.items():
        for (t, c, v) in lst:
            if solver.Value(v):
                schedule.setdefault(t, []).append(lemma)
                n += 1
    return schedule, {"consolidated": n,
                      "status": solver.StatusName(status)}


def build_oracle(conn, episodes, jm, backend="ollama", model=None,
                 ollama_url="http://localhost:11434", pool_min=5, chunk=None,
                 allowed_pos=None, min_zipf=3.0, include=None,
                 progress=lambda *a: None):
    """Build the season oracle: align EVERY viable candidate word across the
    whole season and record the exact per-word, per-episode injectable
    trajectory. Each judged occurrence is written to `conn`'s align cache, so the
    later render reads it back for free (zero extra model calls -- this is what
    makes the CP-SAT solve "free once you have the oracle").

    episodes: list of (ja_path, en_path) in season order.
    Returns (traj, meta, n_eps): traj {lemma: [injectable per episode]},
    meta {lemma: (reading, romaji, pos)}.
    """
    import re
    import pysubs2
    from bll import jp, jmdict
    from bll import gloss as glossm
    from bll import db as dbm
    from bll.cli import overlapping, plaintext, injectable_counts

    chunk = chunk or (40 if backend == "claude" else 12)
    n = len(episodes)
    # Pass 1: analyse every episode once; proxy injectable bounds the candidate
    # pool (model <= proxy, so proxy>=pool_min safely covers anything that could
    # reach the threshold) -- keeps the expensive model pass focused.
    include = include or set()
    eps = []          # [(ja_subs, en_subs, ja_lines, words)]
    proxy_tot, meta, zipf = {}, {}, {}
    for ja_path, en_path in episodes:
        ja = pysubs2.load(ja_path)
        en = pysubs2.load(en_path)
        ja_lines = [jp.clean_sdh(plaintext(e)) for e in ja]
        words = jp.analyze(ja_lines, jm=jm)
        inj = injectable_counts(ja, en, words, jm)
        for l, w in words.items():
            proxy_tot[l] = proxy_tot.get(l, 0) + inj.get(l, 0)
            meta.setdefault(l, (w["reading"], w["romaji"], w["pos"]))
            zipf.setdefault(l, w["zipf"])
        eps.append((ja, en, ja_lines, words))
    # Candidate pool = the selector's own eligibility (POS, zipf, in JMdict, not
    # a stopword) intersected with proxy>=pool_min -- so the model pass only
    # aligns words that could actually be introduced, plus any carried words
    # (`include`) whose trajectory the scheduler needs for slot accounting.
    def eligible(l):
        return (proxy_tot.get(l, 0) >= pool_min
                and (allowed_pos is None or meta[l][2] in allowed_pos)
                and zipf.get(l, 0) >= min_zipf
                and (jm is None or l in jm)
                and l not in jp.STOPWORDS)
    pool = {l for l in proxy_tot if eligible(l)} | (set(include) & set(meta))
    progress(f"oracle: {len(pool)} candidate words across {n} episodes "
             f"({backend})")

    traj = {l: [0] * n for l in pool}
    for i, (ja, en, ja_lines, words) in enumerate(eps):
        cands = {l: w for l, w in words.items() if l in pool}
        occ_id, occurrences, entries = 0, {}, []
        for l, w in cands.items():
            occs, seen = [], set()
            for ci in sorted(w["cues"]):
                ev = ja[ci]
                ens = tuple(overlapping(en, ev.start, ev.end))
                if not ens or ens in seen:
                    continue
                seen.add(ens)
                occ_id += 1
                ent_en = " ".join(plaintext(en[ei]) for ei in ens)
                occs.append({"id": occ_id, "ja": ja_lines[ci], "en": ent_en})
                occurrences[occ_id] = (l, ja_lines[ci], ent_en)
            if occs:
                entries.append({"lemma": l, "reading": w["reading"],
                                "occurrences": occs})
        # serve already-cached occurrences; align the rest in chunks
        lean = []
        for e in entries:
            left = [o for o in e["occurrences"]
                    if dbm.cache_get(conn, o["ja"], o["en"], e["lemma"]) is None]
            if left:
                lean.append({**e, "occurrences": left})
        aligned = {}
        for j in range(0, len(lean), chunk):
            aligned.update(glossm.gloss_and_align(
                lean[j:j + chunk], model=model, backend=backend,
                ollama_url=ollama_url))
        # cache every judged occurrence (raw model word; render re-applies the
        # JMdict veto) and record the post-veto injectable count for the oracle
        repl = {}
        for oid, (lemma, ja_line, en_text) in occurrences.items():
            cached = dbm.cache_get(conn, ja_line, en_text, lemma)
            if cached is not None:
                m = cached["en_word"]
            else:
                m = aligned.get(lemma, {}).get("matches", {}).get(oid)
                dbm.cache_put(conn, ja_line, en_text, lemma, m)
            if m:
                ent = jm.get(lemma) if jm else None
                span = jmdict.gloss_span(lemma, ent, m) if ent else (0, len(m))
                core = m[span[0]:span[1]] if span else None
                if core and re.search(r"(?<![A-Za-z])" + re.escape(core) +
                                      r"(?![A-Za-z])", en_text, re.I):
                    repl[lemma] = repl.get(lemma, 0) + 1
        for l, c in repl.items():
            traj[l][i] = c
        conn.commit()
        progress(f"  oracle e{i + 1}/{n}: {len(cands)} cands, "
                 f"{sum(repl.values())} injectable")
    traj = {l: v for l, v in traj.items() if sum(v) > 0}
    return traj, meta, n


def trajectory_from_oracle_db(db_path, threshold_pool=1):
    """Load {lemma: [injectable per episode]} from an oracle DB built by the
    season pre-pass (tables words/episodes/sightings, sightings.replacements =
    injectable count). Episodes are ordered by episode_id."""
    import sqlite3
    c = sqlite3.connect(db_path)
    eps = [r[0] for r in c.execute("SELECT id FROM episodes ORDER BY id")]
    idx = {e: i for i, e in enumerate(eps)}
    n = len(eps)
    traj = {}
    for lemma, ep, rep in c.execute(
            "SELECT w.lemma, s.episode_id, s.replacements FROM sightings s "
            "JOIN words w ON w.id = s.word_id"):
        traj.setdefault(lemma, [0] * n)[idx[ep]] = rep or 0
    # drop words that never injectably appear
    traj = {l: v for l, v in traj.items() if sum(v) >= threshold_pool}
    return traj, n
