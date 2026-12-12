"""Build the DJ-model datasets (SFT + DPO + eval) from the MTG-Jamendo catalogue.

Approach (B+): the model gets a user request plus ~30 candidate songs from the
catalogue and must return the N best-fitting songs as JSON.

Usage:  python build_dataset.py --catalogue jamendo_catalogue.jsonl --out data/
Requests: real user queries from JAMSessions (filtered by jam_filter.py; JAM train split -> our train, JAM test
split -> our test), each used at most once per split. When a mood's real queries are used up, template phrasings
written with Claude Opus 5.5 are used instead.
"""
import argparse, json, random, os, collections, re

# ---------- mood groups: user-facing mood -> Jamendo mood/theme tags ----------
# CORE tags clearly mean the mood (count double); EXTRA tags fit but are vaguer.
CORE = {
    "calm":      ["relaxing", "calm", "meditative", "soft", "mellow"],
    "happy":     ["happy", "fun", "positive"],
    "energetic": ["energetic", "powerful", "sport", "fast"],
    "sad":       ["sad", "melancholic"],
    "party":     ["party", "groovy", "upbeat"],
    "romantic":  ["love", "romantic"],
    "dark":      ["dark", "horror"],
    "epic":      ["epic", "trailer", "adventure", "dramatic"],
    "inspiring": ["inspiring", "uplifting", "hopeful"],
    "christmas": ["christmas"],
    "summer":    ["summer"],
    "background":["background", "corporate", "advertising", "commercial"],
    "kids":      ["children"],
    "space":     ["space", "soundscape"],
}
EXTRA = {
    "calm": ["ambiental", "slow", "dream"], "happy": ["uplifting", "hopeful"],
    "energetic": ["motivational", "action"], "sad": ["emotional", "ballad"], "party": ["cool", "sexy"],
    "romantic": [], "dark": ["deep", "heavy"], "epic": ["film", "movie", "drama"],
    "inspiring": ["motivational", "positive"], "christmas": ["holiday"], "summer": ["travel", "nature"],
    "background": ["documentary"], "kids": ["funny"], "space": ["ambiental", "dream"],
}
GROUPS = {g: CORE[g] + [t for t in EXTRA[g] if t not in CORE[g]] for g in CORE}

# Tags that contradict a mood: a song with such a tag never counts as fitting, even if it also has a mood tag
# (e.g. a song tagged both "calm" and "energetic" is not a safe calm pick).
CONFLICTS = {
    "calm": ["energetic", "party", "action", "powerful", "fast", "sport", "heavy", "horror", "upbeat", "dark"],
    "happy": ["sad", "melancholic", "dark", "horror", "heavy"],
    "energetic": ["calm", "relaxing", "meditative", "slow", "soft", "sad", "melancholic"],
    "sad": ["happy", "fun", "funny", "party", "upbeat", "positive"],
    "party": ["calm", "meditative", "slow", "sad", "melancholic", "dark", "horror"],
    "romantic": ["horror", "dark", "heavy", "action", "sport", "funny"],
    "dark": ["happy", "fun", "funny", "children", "christmas", "positive"],
    "epic": [], "inspiring": ["sad", "dark", "horror", "melancholic"], "christmas": ["dark", "horror", "summer"],
    "summer": ["dark", "horror", "sad", "melancholic"], "background": ["horror"],
    "kids": ["dark", "horror", "sexy", "heavy", "sad", "melancholic"], "space": ["party", "sport", "fast"],
}
# The situation in the request text adds more tags to avoid.
SITUATIONS = [
    (r"stud|focus|concentrat|read|sleep|meditat|yoga|unwind|homework|work(?!out)|revis|lullab",
     ["energetic", "party", "action", "powerful", "fast", "sport", "heavy", "horror", "upbeat", "dramatic", "epic", "trailer"]),
    (r"workout|gym|run|fitness|sport|training|cardio|hiit|lift|cycling|sprint",
     ["calm", "relaxing", "meditative", "slow", "soft", "sad", "melancholic", "mellow", "dream"]),
    (r"kid|child|toddler|baby|babies|nursery|family", ["dark", "horror", "sexy", "heavy"]),
    (r"party|dance|dancing|club|birthday|celebrat", ["sad", "melancholic", "slow", "meditative"]),
    (r"romantic|date|love|valentine|wedding|anniversar|candle", ["horror", "dark", "heavy", "action", "funny"]),
]


def avoid_tags_for(group, request_text):
    """request_text = the user's own words only (no added 'but no X' / 'N songs' parts), so that
    'nothing dance' never counts as a dance/party situation."""
    tags = set(CONFLICTS[group])
    for pat, extra in SITUATIONS:
        if re.search(r"\b(" + pat + ")", request_text.lower()):
            tags |= set(extra)
    return sorted(tags - set(GROUPS[group]))  # never avoid the mood's own tags

# ---------- request phrasings per group (first 75% train, last 25% test) ----------
PHRASES = {
    "calm": ["music to study to", "something chill for focusing on homework", "calm songs to fall asleep to",
             "relaxing tracks for a lazy Sunday morning", "quiet music for reading a book", "songs to unwind after work",
             "soft background music for meditation", "peaceful music for a rainy afternoon",
             "something mellow for late-night coding", "gentle tunes for yoga", "calming music for a stressful day",
             "low-key music to help me concentrate"],
    "happy": ["feel-good songs to start my day", "happy music for cleaning the apartment", "cheerful tracks for a sunny walk",
              "songs that put me in a good mood", "fun music for a family breakfast", "positive vibes for my morning commute",
              "uplifting songs for a good day", "bright and joyful music",
              "something cheerful to cook to", "songs to make me smile", "a happy playlist for a picnic",
              "light, positive music for a weekend"],
    "energetic": ["workout music for the gym", "high energy songs for running", "pump-up music before a match",
                  "energetic tracks to keep me awake while driving", "powerful music for lifting weights",
                  "fast songs for a cycling session", "motivating music for a HIIT workout",
                  "something intense to get me going", "songs to boost my energy", "music for a sprint training",
                  "adrenaline music for sports", "energetic beats for a morning run"],
    "sad": ["sad songs for a breakup", "melancholic music for a rainy night", "emotional songs when I feel down",
            "music for missing someone", "slow sad songs to cry to", "something melancholic for a lonely evening",
            "emotional ballads", "music that matches a heavy heart",
            "songs for a sad, grey day", "music for remembering old times", "something emotional and quiet",
            "heartbreak music"],
    "party": ["party music for tonight", "groovy songs for a house party", "upbeat music for a birthday party",
              "something to dance to with friends", "cool tracks for a pre-party", "music for a Friday night",
              "songs to get the party started", "groovy music for a bar",
              "upbeat tracks for a party playlist", "music for dancing all night", "fun songs for a club night",
              "something groovy for a get-together"],
    "romantic": ["romantic songs for a date night", "love songs for my partner", "music for a candlelight dinner",
                 "romantic music for an anniversary", "songs about love", "something romantic for a slow dance",
                 "love music for Valentine's Day", "tender songs for a cozy evening together",
                 "songs for a romantic road trip", "music for a proposal", "romantic background music",
                 "love songs for a wedding dinner"],
    "dark": ["dark music for a horror game night", "creepy songs for Halloween", "deep and dark tracks",
             "heavy, gloomy music", "music for a scary story", "dark atmosphere for writing a thriller",
             "something sinister and deep", "spooky music for a haunted house party",
             "dark music for a night drive", "eerie soundscape for a horror film", "brooding, dark tracks",
             "music with a dark mood"],
    "epic": ["epic music for a movie trailer", "cinematic tracks for my video", "dramatic music for a battle scene",
             "adventure music for a travel vlog", "epic songs for a D&D session", "film music for a short film",
             "big dramatic soundtrack music", "heroic music for a game montage",
             "cinematic music for a wedding video", "epic background for a presentation intro",
             "music that sounds like a movie", "dramatic orchestral style tracks"],
    "inspiring": ["inspiring music for a presentation", "motivational songs for studying for exams",
                  "uplifting music to keep going", "hopeful songs for a new beginning", "inspiring tracks for a startup pitch video",
                  "music to feel motivated", "something inspiring for a graduation", "hopeful music for hard times",
                  "inspiring background for a TED-style talk", "songs that make me believe in myself",
                  "motivational music for a new year", "uplifting music for a charity video"],
    "christmas": ["christmas music for the holidays", "songs for decorating the christmas tree", "holiday music for a family dinner",
                  "festive songs for a christmas party", "music for a winter holiday evening", "christmas background music for a shop",
                  "holiday tunes for baking cookies", "christmas songs for kids",
                  "music for christmas eve", "festive holiday playlist", "holiday music for wrapping presents",
                  "christmas vibes"],
    "summer": ["summer music for the beach", "travel songs for a road trip", "music for a summer barbecue",
               "nature sounds and summer vibes", "songs for a holiday by the sea", "music for a travel video",
               "sunny summer tracks", "music for a hike in nature",
               "summer songs for a pool party", "music for a train journey", "vacation vibes",
               "songs for a summer evening outside"],
    "background": ["background music for a company video", "music for an advertisement", "corporate background tracks",
                   "music for a product demo", "background music for a documentary", "neutral music for a podcast intro",
                   "music for a business presentation", "commercial music for a TV spot",
                   "background music for an explainer video", "music for a marketing clip", "corporate music for an event",
                   "documentary-style background tracks"],
    "kids": ["music for children", "fun songs for a kids' party", "playful music for toddlers",
             "funny songs for children", "music for a kids' video", "songs for a children's birthday",
             "happy music for kids playing", "silly songs for kids",
             "music for a children's cartoon", "playful tracks for a school event", "kids' playtime music",
             "funny music for a family game"],
    "space": ["spacey ambient music", "music that feels like floating in space", "dreamy soundscapes",
              "atmospheric music for stargazing", "ambient tracks for a sci-fi scene", "dreamy music for daydreaming",
              "cosmic soundscape music", "ethereal background music",
              "space music for a planetarium", "dream-like ambient tracks", "floaty atmospheric songs",
              "music for a night sky timelapse"],
}

GENRE_WORDS = {"electronic": "electronic", "ambient": "ambient", "pop": "pop", "classical": "classical",
               "rock": "rock", "chillout": "chillout", "jazz": "jazz", "hiphop": "hip-hop", "folk": "folk",
               "dance": "dance", "orchestral": "orchestral", "lounge": "lounge",
               "indie": "indie", "house": "house", "newage": "new age", "world": "world music"}

OPENERS = ["{x}", "I need {x}", "Can you make me a playlist: {x}", "Give me {x}", "Looking for {x}",
           "Play me {x}", "{x}, please", "Make a playlist with {x}"]
TEST_OPENERS = ["Could you put together {x}?", "Any ideas for {x}?", "Hey DJ, {x}"]

SYSTEM = ("You are a DJ assistant. You receive a music request and a list of candidate songs. "
          "Pick songs ONLY from the candidates that best fit the request. Rules: return exactly the requested "
          "number of songs, no duplicates, at most 2 songs per artist, respect any genre the user wants or "
          "does not want. Answer only with JSON: {\"playlist\": [{\"id\": ..., \"title\": ..., \"artist\": ...}]}")

N_CANDIDATES = 30
SIZES = [5, 6, 8, 10, 10, 10, 12]
MAX_RELEVANT = 20     # relevant songs per example (at most)
MAX_QUERY_TRIES = 3   # a real query that can't be turned into an example is retried, then logged as failed


def artist_key(name):
    """Conservative name fallback: case/spacing variants match; punctuation and accents remain."""
    import unicodedata
    return " ".join(unicodedata.normalize("NFKC", name).casefold().split())


def artist_identity(song):
    """Prefer the source artist ID; never trust an old, punctuation-folded artist_key."""
    return ("id:" + str(song["artist_id"])) if song.get("artist_id") else ("name:" + artist_key(song["artist"]))


def load_catalogue(path, artist_metadata=None):
    with open(path, encoding="utf-8") as stream:
        songs = [json.loads(line) for line in stream if line.strip()]
    songs = [s for s in songs if s["title"].strip() and s["artist"].strip()]
    identities = None
    if artist_metadata:
        # Literal quotes in MTG's TSV are not CSV quoting.
        with open(artist_metadata, encoding="utf-8") as stream:
            header = stream.readline().rstrip("\r\n").split("\t")
            identities = {p[0]: dict(zip(header, p))["ARTIST_ID"] for line in stream
                          if len(p := line.rstrip("\r\n").split("\t")) >= len(header)}
    for s in songs:
        if identities is not None:
            if s["track_id"] not in identities:
                raise ValueError(f"{s['track_id']} has no artist ID in {artist_metadata}")
            s["artist_id"] = identities[s["track_id"]]
        s["artist_key"] = artist_identity(s)
    return songs


def fits(song, group, avoid_tags):
    """A song fits the mood if it has one of the mood's tags and none of the tags to avoid."""
    return bool(set(GROUPS[group]) & set(song["moods"])) and not set(avoid_tags) & set(song["moods"])


def relevance(song, group, want_genre, avoid_tags):
    if not fits(song, group, avoid_tags):
        return 0
    moods = set(song["moods"])
    score = 2 * len(set(CORE[group]) & moods) + len(set(EXTRA[group]) & moods - set(CORE[group]))
    return score + (2 if want_genre and want_genre in song["genres"] else 0)


JAM = {}        # (split, group) -> list of {"query", "genre"}; filled in main() from jam_mapped*.jsonl
JAM_QUEUE = {}  # (split, group) -> queue of {"q": query, "tries": n}
JAM_LOG = {}    # split -> Counter(used, failed)


def make_request(rng, group, split):
    """Returns (text, base, n, want, avoid, source, jam_item); base = the request without the added constraints.
    A real query is only taken out of the queue for good once its example is built (see build_example)."""
    n = rng.choice(SIZES)
    want = avoid = None
    queue = JAM_QUEUE.get((split, group))
    if queue:
        item = queue.pop()
        q = item["q"]
        text, want = q["query"].strip().rstrip(".!"), q["genre"]
        base = text
        if not want and rng.random() < 0.25:
            avoid = rng.choice(list(GENRE_WORDS))
            text += rng.choice([f", but no {GENRE_WORDS[avoid]}", f" (please avoid {GENRE_WORDS[avoid]})", f", nothing {GENRE_WORDS[avoid]}"])
        text += rng.choice([f". {n} songs.", f" — {n} tracks please.", f". Give me {n}."])
        return text, base, n, want, avoid, "jam", item
    ph = PHRASES[group]
    cut = int(len(ph) * 0.75)
    # train: train phrasings + train openers; test: held-out phrasings + held-out openers;
    # val: train phrasings + held-out openers -> no request text is identical to one in train or test
    phrase = rng.choice(ph[cut:] if split == "test" else ph[:cut])
    opener = rng.choice(OPENERS if split == "train" else TEST_OPENERS)
    r = rng.random()
    if r < 0.35:
        want = rng.choice(list(GENRE_WORDS))
    elif r < 0.55:
        avoid = rng.choice(list(GENRE_WORDS))
    text = opener.format(x=phrase)
    base = text
    if want:
        text += rng.choice([f", preferably {GENRE_WORDS[want]}", f" — {GENRE_WORDS[want]} style", f", something {GENRE_WORDS[want]}"])
    if avoid:
        text += rng.choice([f", but no {GENRE_WORDS[avoid]}", f" (please avoid {GENRE_WORDS[avoid]})", f", nothing {GENRE_WORDS[avoid]}"])
    text += rng.choice([f". {n} songs.", f" — {n} tracks please.", f". Give me {n}."])
    return text, base, n, want, avoid, "template", None


def song_key(s):
    return s.get("dup_group") or s["track_id"]


def unique_versions(songs):
    """Keep one song per dup_group, so two versions of one song are never both candidates."""
    seen, out = set(), []
    for s in songs:
        k = song_key(s)
        if k not in seen:
            seen.add(k); out.append(s)
    return out


def pick_gold(cands, group, want, avoid, n, avoid_tags):
    scored = [(relevance(s, group, want, avoid_tags), s) for s in cands]
    scored = [(sc, s) for sc, s in scored if sc > 0 and not (avoid and avoid in s["genres"])]
    scored.sort(key=lambda x: -x[0])
    out, per_artist = [], collections.Counter()
    for sc, s in scored:
        if per_artist[artist_identity(s)] >= 2:
            continue
        out.append(s); per_artist[artist_identity(s)] += 1
        if len(out) == n:
            break
    return out


def fmt_song(s):
    return f"{s['track_id']} | {s['title']} — {s['artist']} | moods: {', '.join(s['moods'])} | genres: {', '.join(s['genres']) or '-'}"


def fmt_answer(songs):
    return json.dumps({"playlist": [{"id": s["track_id"], "title": s["title"], "artist": s["artist"]} for s in songs]},
                      ensure_ascii=False)


_FIT_CACHE = {}


def build_example(rng, pool, split, counters):
    """One example with exactly N_CANDIDATES different songs (no two versions of one song):
    relevant (fits mood + situation, allowed genre) + traps (fits mood, forbidden genre) + distractors (other mood)."""
    group = rng.choice(list(GROUPS))
    text, base, n, want, avoid, source, item = make_request(rng, group, split)
    avoid_tags = avoid_tags_for(group, base)

    def fail(reason):
        counters["fail_" + reason] += 1
        if item is not None:  # put the real query back; drop it only after MAX_QUERY_TRIES failures
            item["tries"] += 1
            if item["tries"] < MAX_QUERY_TRIES:
                JAM_QUEUE[(split, group)].insert(rng.randrange(len(JAM_QUEUE[(split, group)]) + 1), item)
            else:
                JAM_LOG[split]["failed"] += 1
        return None

    key = (id(pool), group, tuple(avoid_tags))
    if key not in _FIT_CACHE:
        _FIT_CACHE[key] = [s for s in pool if fits(s, group, avoid_tags)]
    fitting = _FIT_CACHE[key]
    rel_all = unique_versions([s for s in fitting if not (avoid and avoid in s["genres"])])
    if len(rel_all) < n + 2:
        return fail("too_few_fitting_songs")
    if want:
        with_g = [s for s in rel_all if want in s["genres"]]
        if len(with_g) < 3:
            return fail("genre_not_in_catalogue_for_mood")
        rel_pick = rng.sample(with_g, min(len(with_g), n // 2 + 2))
        rest = [s for s in rel_all if s not in rel_pick]
        rel_pick += rng.sample(rest, min(len(rest), max(0, min(MAX_RELEVANT, n + 4) - len(rel_pick))))
    else:
        rel_pick = rng.sample(rel_all, min(len(rel_all), n + 4))
    # sometimes add a cluster of songs by one artist, so the "max 2 per artist" rule really has to be applied
    cluster = []
    if rng.random() < 0.25:
        by_artist = collections.defaultdict(list)
        for s in rel_all:
            by_artist[artist_identity(s)].append(s)
        big = [a for a, ss in by_artist.items() if len(ss) >= 3]
        if big:
            a_ = rng.choice(big)
            cluster = [s for s in rng.sample(by_artist[a_], min(4, len(by_artist[a_])))]
    rel_pick = unique_versions(rel_pick + cluster)[:MAX_RELEVANT]
    trap_pool = unique_versions([s for s in fitting if avoid and avoid in s["genres"]])
    trap = rng.sample(trap_pool, min(4, len(trap_pool)))
    used = {song_key(s) for s in rel_pick + trap}
    tags = set(GROUPS[group])
    dkey = (id(pool), group)
    if dkey not in _FIT_CACHE:
        _FIT_CACHE[dkey] = [s for s in pool if not tags & set(s["moods"])]
    distract_pool = [s for s in _FIT_CACHE[dkey] if song_key(s) not in used]  # full eligible pool
    n_distract = N_CANDIDATES - len(rel_pick) - len(trap)
    if n_distract < 1 or len(distract_pool) < n_distract:
        return fail("not_enough_distractors")
    distract = unique_versions(rng.sample(distract_pool, min(len(distract_pool), n_distract * 2)))[:n_distract]
    cands = rel_pick + trap + distract
    if len(cands) != N_CANDIDATES or len({song_key(s) for s in cands}) != N_CANDIDATES:
        return fail("candidate_count")
    rng.shuffle(cands)
    gold = pick_gold(cands, group, want, avoid, n, avoid_tags)
    if len(gold) < n:
        return fail("gold_too_short")
    if item is not None:
        JAM_LOG[split]["used"] += 1
    user = text + "\n\nCandidate songs:\n" + "\n".join(fmt_song(s) for s in cands)
    meta = {"source": source, "group": group, "n": n, "want_genre": want, "avoid_genre": avoid, "avoid_tags": avoid_tags,
            "composition": {"relevant": len(rel_pick), "traps": len(trap), "distractors": len(distract),
                            "artist_cluster": len(cluster)},
            "candidate_ids": [s["track_id"] for s in cands], "gold_ids": [s["track_id"] for s in gold]}
    return user, gold, cands, meta


def violations(playlist, cands, meta):
    """Rules a playlist breaks (same rules as eval.py). Empty list = a valid, fully fitting playlist."""
    by_id = {s["track_id"]: s for s in cands}
    ids = [s["track_id"] for s in playlist]
    out = []
    if len(ids) != meta["n"]:
        out.append("wrong_count")
    if any(i not in by_id for i in ids):
        out.append("hallucinated")
    keys = [song_key(by_id[i]) if i in by_id else i for i in ids]
    if len(set(keys)) != len(keys):
        out.append("duplicate")
    real = [by_id[i] for i in ids if i in by_id]
    if meta["avoid_genre"] and any(meta["avoid_genre"] in s["genres"] for s in real):
        out.append("forbidden_genre")
    if max(collections.Counter(artist_identity(s) for s in real).values(), default=0) > 2:
        out.append("artist_limit")
    if any(not fits(s, meta["group"], meta["avoid_tags"]) for s in real):
        out.append("wrong_mood")
    return out


def corrupt(rng, gold, cands, meta, kind):
    bad = list(gold)
    if kind == "forbidden_genre":
        trap = [s for s in cands if meta["avoid_genre"] and meta["avoid_genre"] in s["genres"]]
        if not trap:
            return None
        bad[rng.randrange(len(bad))] = rng.choice(trap)
    elif kind == "wrong_mood":
        wrong = [s for s in cands if not fits(s, meta["group"], meta["avoid_tags"])
                 and not (meta["avoid_genre"] and meta["avoid_genre"] in s["genres"])]
        k = max(1, len(bad) // 2)
        if len(wrong) < k:
            return None
        for i, s in zip(rng.sample(range(len(bad)), k), rng.sample(wrong, k)):
            bad[i] = s
    elif kind == "duplicate":
        bad[-1] = bad[0]
        if len(bad) > 3:
            bad[-2] = bad[1]
    elif kind == "hallucinated":
        fakes = ["Midnight Echoes", "Golden Hour Drive", "Neon Heartbeat", "Ocean of Dreams", "Lost in Tokyo"]
        for i in rng.sample(range(len(bad)), min(2, len(bad))):
            bad[i] = {"track_id": f"track_{rng.randint(9000000, 9999999)}", "title": rng.choice(fakes),
                      "artist": rng.choice(["The Night Owls", "DJ Aurora", "Luna Park"])}
    elif kind == "wrong_count":
        bad = bad[: max(1, len(bad) - 3)]
    elif kind == "artist_limit":
        by_artist = collections.defaultdict(list)
        for s in cands:
            if fits(s, meta["group"], meta["avoid_tags"]):
                by_artist[artist_identity(s)].append(s)
        big = [a for a, ss in by_artist.items() if len(ss) >= 3]
        if not big:
            return None
        trio = by_artist[rng.choice(big)][:3]
        keep = [s for s in bad if artist_identity(s) != artist_identity(trio[0])][: max(0, len(bad) - 3)]
        bad = keep + trio
        rng.shuffle(bad)
    return bad


KINDS = ["wrong_mood", "wrong_mood", "duplicate", "hallucinated", "wrong_count", "forbidden_genre", "artist_limit"]


def make_rejected(rng, gold, cands, meta):
    """Corrupt the gold playlist one way (for DPO). Checked: the result differs from the gold answer and
    breaks at least one rule; otherwise another corruption is tried. Returns (None, None) if none works."""
    first = rng.choice(KINDS)
    for kind in [first] + [k for k in dict.fromkeys(KINDS) if k != first]:
        bad = corrupt(rng, gold, cands, meta, kind)
        if bad is None or fmt_answer(bad) == fmt_answer(gold):
            continue
        if violations(bad, cands, meta):
            return bad, kind
    return None, None


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t.lower())).strip()


def check_mood_coverage(split, pool):
    """Every mood needs enough catalogue songs for the biggest playlist; report how many each has."""
    cov = {}
    for g in GROUPS:
        cov[g] = len(unique_versions([s for s in pool if fits(s, g, CONFLICTS[g])]))
    low = {g: c for g, c in cov.items() if c < max(SIZES) + 4}
    if low:
        raise SystemExit(f"[{split}] not enough songs for moods {low}; need at least {max(SIZES) + 4} each")
    return cov


def leakage_checks(rows_tr, rows_te):
    """Prove two splits are separate: no shared requests, real queries, songs or artists."""
    req = lambda r: norm(r["prompt"][1]["content"].split("\n\n")[0])
    songs = lambda rows: {i for r in rows for i in r["candidate_ids"]}
    artists = lambda rows: {artist_identity(c) for r in rows for c in r["candidates"].values()}
    jam_q = lambda rows: {norm(r["jam_query"]) for r in rows if r.get("jam_query")}
    res = {"shared_requests": len({req(r) for r in rows_tr} & {req(r) for r in rows_te}),  # artists compared by artist_key
           "shared_real_queries": len(jam_q(rows_tr) & jam_q(rows_te)),
           "shared_songs": len(songs(rows_tr) & songs(rows_te)),
           "shared_artists": len(artists(rows_tr) & artists(rows_te))}
    bad = {k: v for k, v in res.items() if v}
    if bad:
        raise SystemExit(f"LEAKAGE between splits: {bad}")
    return {**res, "result": "OK, separate"}


NEAR_DUP_THRESHOLD = 0.9


def drop_near_duplicate_queries(a):
    """JAM's own split only separates identical texts, so rewordings ("Romantic evening music ideas" vs
    "Evening romantic music ideas") can sit in train and test. Remove val/test queries whose character
    TF-IDF cosine similarity to ANY train query (balanced and full file) is >= NEAR_DUP_THRESHOLD, and test
    queries that are near-duplicates of val queries. Train is never changed."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    train_q = set()
    paths = {a.jam_train, a.jam_test}
    for p in list(paths):
        if p:
            d = os.path.dirname(p)
            paths |= {os.path.join(d, "jam_mapped.jsonl"), os.path.join(d, "jam_mapped_balanced.jsonl")}
    for path in paths:
        if path and os.path.exists(path):
            train_q |= {json.loads(l)["query"].strip().rstrip(".!") for l in open(path, encoding="utf-8")
                        if json.loads(l)["jam_set"] == "train"}
    train_q = sorted(train_q)
    held = {sp: [q for g in GROUPS for q in JAM.get((sp, g), [])] for sp in ("val", "test")}
    if not train_q or not any(held.values()):
        return {}
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
    vec.fit(train_q + [q["query"] for qs in held.values() for q in qs])
    t_mat = vec.transform(train_q)
    report, drop = {}, {"val": set(), "test": set()}
    for sp in ("val", "test"):
        qs = held[sp]
        if not qs:
            continue
        sims = cosine_similarity(vec.transform([q["query"] for q in qs]), t_mat).max(axis=1)
        drop[sp] = {id(q) for q, s_ in zip(qs, sims) if s_ >= NEAR_DUP_THRESHOLD}
    # test vs (kept) val
    v_kept = [q for q in held["val"] if id(q) not in drop["val"]]
    t_left = [q for q in held["test"] if id(q) not in drop["test"]]
    if v_kept and t_left:
        sims = cosine_similarity(vec.transform([q["query"] for q in t_left]), vec.transform([q["query"] for q in v_kept])).max(axis=1)
        drop["test"] |= {id(q) for q, s_ in zip(t_left, sims) if s_ >= NEAR_DUP_THRESHOLD}
    for sp in ("val", "test"):
        for g in GROUPS:
            if (sp, g) in JAM:
                JAM[(sp, g)] = [q for q in JAM[(sp, g)] if id(q) not in drop[sp]]
        report[sp] = {"queries_before": len(held[sp]), "near_duplicates_removed": len(drop[sp])}
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalogue", default="jamendo_catalogue.jsonl")
    ap.add_argument("--artist-metadata", required=True,
                    help="Official raw.meta.tsv: partition and enforce artist limits by stable ID. Required: "
                         "the name fallback does not merge spelling variants, so splits could share artists")
    ap.add_argument("--out", default="data")
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--n_val", type=int, default=300)
    ap.add_argument("--n_test", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jam_train", default="jam_mapped_balanced.jsonl",
                    help="queries for train: jam_mapped_balanced.jsonl (default) or jam_mapped.jsonl (all queries)")
    ap.add_argument("--jam_test", default="jam_mapped_balanced.jsonl",
                    help="queries for val and test (keep fixed to compare variants)")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--test_dir", default="data", help="where the fixed val and test sets are, for the leakage checks")
    ap.add_argument("--max_attempts_factor", type=int, default=20, help="stop after n_examples x this many attempts")
    ap.add_argument("--write_train_eval", action="store_true",
                    help="also export current train rows in evaluation format for offline GRPO")
    a = ap.parse_args()
    for path, want in [(a.jam_train, "train"), (a.jam_test, "val"), (a.jam_test, "test")]:
        if not path or not os.path.exists(path):
            print(f"WARNING: {path} not found -> no real queries for {want}, templates only")
            continue
        for l in open(path, encoding="utf-8"):
            q = json.loads(l)
            if q["jam_set"] != want:  # JAM's own train / val / test split keeps the queries apart
                continue
            if q.get("genre") == "unspecified":
                q["genre"] = None  # the user named no genre -> no genre wish (this is not missing data)
            JAM.setdefault((want, q["group"]), []).append(q)
    near_dup_report = drop_near_duplicate_queries(a)
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)

    songs = load_catalogue(a.catalogue, a.artist_metadata)
    # hold out 20% of artists for test and the next 10% for val -> no song and no artist shared between splits
    # split by stable artist ID (artist_key = artist_identity), so aliases of one artist land in the same split
    artists = sorted({s["artist_key"] for s in songs})
    rng.shuffle(artists)
    test_artists = set(artists[: len(artists) // 5])
    val_artists = set(artists[len(artists) // 5: len(artists) // 5 + len(artists) // 10])
    split_songs = {"train": [s for s in songs if s["artist_key"] not in test_artists | val_artists],
                   "val": [s for s in songs if s["artist_key"] in val_artists],
                   "test": [s for s in songs if s["artist_key"] in test_artists]}

    stats, eval_rows = {}, {}
    for split, n_ex in [("train", a.n_train), ("val", a.n_val), ("test", a.n_test)]:
        if split not in a.splits.split(","):
            continue
        rng = random.Random(f"{a.seed}-{split}")  # own RNG per split: the test set is identical for every train variant
        JAM_LOG[split] = collections.Counter()
        for g in GROUPS:
            q = [{"q": x, "tries": 0} for x in JAM.get((split, g), [])]
            rng.shuffle(q)
            JAM_QUEUE[(split, g)] = q
        pool = split_songs[split]
        coverage = check_mood_coverage(split, pool)
        sft, dpo, ev, kinds, counters = [], [], [], collections.Counter(), collections.Counter()
        jam_by_mood, ex_by_mood, comp, requests = collections.Counter(), collections.Counter(), [], collections.Counter()
        attempts, max_attempts = 0, n_ex * a.max_attempts_factor
        while len(sft) < n_ex:
            attempts += 1
            if attempts > max_attempts:
                raise SystemExit(f"[{split}] stopped: only {len(sft)} of {n_ex} examples after {max_attempts} attempts. "
                                 f"Failures: {dict(counters)}")
            ex = build_example(rng, pool, split, counters)
            if not ex:
                continue
            user, gold, cands, meta = ex
            assert len(cands) == N_CANDIDATES and not violations(gold, cands, meta)
            bad, kind = make_rejected(rng, gold, cands, meta)
            if bad is None:
                counters["fail_no_valid_rejected"] += 1
                continue
            jam_by_mood[meta["group"]] += meta["source"] == "jam"
            ex_by_mood[meta["group"]] += 1
            comp.append(meta["composition"])
            requests[user.split("\n\n")[0]] += 1
            prompt = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
            chosen = [{"role": "assistant", "content": fmt_answer(gold)}]
            sft.append({"prompt": prompt + chosen})
            kinds[kind] += 1
            dpo.append({"prompt": prompt, "chosen": chosen,
                        "rejected": [{"role": "assistant", "content": fmt_answer(bad)}]})
            jam_query = user.split("\n\n")[0] if meta["source"] == "jam" else None
            ev.append({"prompt": prompt, **meta, "jam_query": jam_query,
                       "candidates": {s["track_id"]: {"moods": s["moods"], "genres": s["genres"], "artist": s["artist"],
                                                      "artist_key": s["artist_key"], "artist_id": s.get("artist_id"), "dup_group": s.get("dup_group")}
                                      for s in cands}})
        eval_rows[split] = ev
        files = [("sft", sft), ("dpo", dpo)] + ([("eval", ev)] if split != "train" or a.write_train_eval else [])
        for name, rows in files:
            with open(os.path.join(a.out, f"{name}_{split}.jsonl"), "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_jam = sum(jam_by_mood.values())
        avg = lambda k: round(sum(c[k] for c in comp) / len(comp), 1)
        rng_ = lambda k: f"{min(c[k] for c in comp)}-{max(c[k] for c in comp)}"
        stats[split] = {"songs": len(pool), "artists": len({s['artist_key'] for s in pool}), "examples": len(sft),
                        "attempts": attempts, "from_jam": n_jam, "jam_share": f"{100 * n_jam / len(sft):.1f}%",
                        "real_queries": {"available": sum(len(JAM.get((split, g), [])) for g in GROUPS),
                                         "used": JAM_LOG[split]["used"], "failed_after_retries": JAM_LOG[split]["failed"],
                                         "left_unused": sum(len(JAM_QUEUE[(split, g)]) for g in GROUPS)},
                        "unique_requests": len(requests), "most_repeated_request": requests.most_common(1)[0][1],
                        "per_mood_examples_(jam)": {g: f"{ex_by_mood[g]} ({jam_by_mood[g]})" for g in GROUPS},
                        "fitting_songs_per_mood": coverage,
                        "composition_avg_(min-max)": {k: f"{avg(k)} ({rng_(k)})" for k in ("relevant", "traps", "distractors", "artist_cluster")},
                        "rejected_kinds": dict(kinds), "build_failures": dict(counters)}
    # leakage checks between every pair of splits; splits not built in this run are read from --test_dir
    rows = dict(eval_rows)
    for sp in ("val", "test"):
        p = os.path.join(a.test_dir, f"eval_{sp}.jsonl")
        if sp not in rows and os.path.exists(p):
            rows[sp] = [json.loads(l) for l in open(p, encoding="utf-8")]
    checks = {}
    for x, y in [("train", "val"), ("train", "test"), ("val", "test")]:
        if x in rows and y in rows and (x in eval_rows or y in eval_rows):
            checks[f"{x}_vs_{y}"] = leakage_checks(rows[x], rows[y])
    stats["leakage_checks"] = checks or {"skipped": "no pair of splits to compare"}
    stats["near_duplicate_queries_removed"] = near_dup_report
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
