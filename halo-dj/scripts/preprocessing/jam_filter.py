"""Filter the JAM (JAMSessions) user queries down to mood/situation requests that the
Jamendo catalogue can answer, and map each one to a mood group (+ optional genre).

Usage: python jam_filter.py --jam jam_queries.tsv --out jam_mapped.jsonl
Input: jam_queries.tsv extracted from JAMSessions avg_query.tsv (columns query_id, aug_query, set).
"""
import argparse, csv, json, re, collections


MOOD_KEYWORDS = {
    "calm": ["calm", "chill", "relax", "serene", "peaceful", "soothing", "mellow", "study", "studying", "focus",
             "concentrat", "sleep", "meditat", "lofi", "lo-fi", "gentle", "quiet", "unwind", "zen", "tranquil", "reading", "spa"],
    "happy": ["happy", "joy", "cheerful", "feel-good", "feel good", "good mood", "sunny", "smile", "positive", "fun "],
    "energetic": ["workout", "gym", "running", "run ", "fitness", "training", "energ", "pump", "cardio", "sport",
                  "motivat", "power", "intense", "hiit", "cycling", "boost"],
    "sad": ["sad", "melanchol", "heartbreak", "breakup", "break-up", "cry", "tears", "emotional", "lonely", "nostalgic mood"],
    "party": ["party", "dance", "dancing", "club", "groov", "festive night", "friday night", "pre-party", "upbeat", "banger"],
    "romantic": ["romantic", "love song", "love songs", "date night", "valentine", "sensual", "sexy", "couple"],
    "dark": ["dark", "horror", "halloween", "creepy", "spooky", "gloomy", "eerie", "sinister"],
    "epic": ["epic", "cinematic", "soundtrack", "movie", "film", "trailer", "dramatic", "adventure", "heroic"],
    "inspiring": ["inspir", "uplifting", "hopeful", "empower"],
    "christmas": ["christmas", "xmas", "holiday", "noel", "noël"],
    "summer": ["summer", "beach", "road trip", "roadtrip", "travel", "vacation", "holiday vibes", "nature", "sunset"],
    "background": ["background", "corporate", "office", "work music", "working", "podcast", "presentation", "documentary"],
    "kids": ["kids", "children", "child", "toddler", "nursery", "lullab"],
    "space": ["ambient", "atmospheric", "dreamy", "ethereal", "space", "cosmic", "soundscape"],
}


GENRE_KEYWORDS = {"jazz": "jazz", "classical": "classical", "piano": "piano", "electro": "electronic",
                  "electronic": "electronic", "edm": "electronic", "techno": "techno", "house": "house",
                  "rock": "rock", "pop": "pop", "hip hop": "hiphop", "hip-hop": "hiphop", "hiphop": "hiphop",
                  "rap": "rap", "folk": "folk", "acoustic": "acoustic", "ambient": "ambient", "lounge": "lounge",
                  "orchestral": "orchestral", "metal": "metal", "blues": "blues", "reggae": "reggae",
                  "funk": "funk", "indie": "indie", "chillout": "chillout", "world": "world", "trance": "trance",
                  "soul": "soul", "latin": "latin", "country": "country", "punk": "punkrock"}


BLOCK = re.compile(
    r"(\b(19|20)\d\d\b|\b\d0s\b|\btop\s?\d+|\bhits?\b|\bbest of\b|\bchart|\bdisney|\bnaruto|\banime|\bk-?pop|\bkaraoke|"
    r"\beurovision|\bsertanejo|\bforr[oó]|\bpagode|\bsamba|\bmpb\b|\bfrench|\bbrazil|\bitalian|\bgerman|\bspanish|"
    r"\barabic|\bafro|\bshatta|\bremix|\bcover|\bclassic hits|\blegend|\bicon|\bartist|\bfeaturing|\bfeat\.?\b|"
    r"\bcatholic|\bgospel|\bworship|\bvariety|\bvariet[ée]|\bnew releases?|\bviral|\btiktok|\bcollection of\b [A-Z]|\bsex\b|\bsexual)",
    re.I)


def find_groups(q):
    ql = " " + q.lower() + " "
    hits = collections.Counter()
    for g, kws in MOOD_KEYWORDS.items():
        for k in kws:
            if re.search(r"(?<![a-z])" + re.escape(k), ql):
                hits[g] += 1
    return hits


def find_genre(q):
    ql = " " + q.lower() + " "
    for k, tag in GENRE_KEYWORDS.items():
        if re.search(r"(?<![a-z])" + re.escape(k) + r"(?![a-z])", ql):
            return tag
    return None


def proper_noun_like(q):
    """Flag queries that still look like they name artists: 2+ capitalised words that are not known vocabulary."""
    known = set(k for ks in MOOD_KEYWORDS.values() for k in ks) | set(GENRE_KEYWORDS) | {
        "music", "songs", "song", "tracks", "track", "playlist", "mix", "vibes", "vibe", "for", "and", "the", "a",
        "essential", "essentials", "curated", "collection", "selection", "perfect", "ultimate", "night", "morning",
        "evening", "day", "time", "beats", "tunes", "sounds", "instrumental", "soft", "slow", "fast", "warm",
        "cozy", "deep", "late", "nights", "weekend", "sunday", "relaxing", "chill", "best", "top", "your", "with"}
    words = re.findall(r"[A-Za-zÀ-ÿ']+", q)
    caps = [w for w in words[1:] if w[0].isupper() and w.lower() not in known]
    return len(caps) >= 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jam", default="jam_queries.tsv")
    ap.add_argument("--out", default="jam_mapped.jsonl")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.jam, encoding="utf-8"), delimiter="\t"))
    kept, why = [], collections.Counter()
    for r in rows:
        q = (r["aug_query"] or "").strip()
        if not q or len(q) > 120:
            why["empty_or_long"] += 1; continue
        if BLOCK.search(q):
            why["names_era_region"] += 1; continue
        hits = find_groups(q)
        if not hits:
            why["no_mood"] += 1; continue
        if proper_noun_like(q):
            why["looks_like_artist"] += 1; continue
        group = hits.most_common(1)[0][0]
        kept.append({"query_id": r["query_id"], "query": q, "jam_set": r["set"], "group": group,
                     "genre": find_genre(q)})
    with open(a.out, "w", encoding="utf-8") as f:
        for k in kept:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
    print("total:", len(rows), "kept:", len(kept), "dropped:", dict(why))
    print("by JAM split:", dict(collections.Counter(k["jam_set"] for k in kept)))
    print("by mood:", dict(collections.Counter(k["group"] for k in kept).most_common()))
    print("with genre:", sum(1 for k in kept if k["genre"]))


if __name__ == "__main__":
    main()
