"""Build and clean the Jamendo song catalogue (jamendo_catalogue.jsonl) from the MTG-Jamendo files.

Needs these files from github.com/MTG/mtg-jamendo-dataset/tree/master/data in --src:
  raw.meta.tsv, autotagging_moodtheme.tsv, autotagging_genre.tsv, raw_30s.tsv, tag_map.json
Usage: python build_catalogue.py --src <folder> --out jamendo_catalogue.jsonl

Cleaning (nothing is invented; songs are never removed just for sharing a title and artist):
- text: HTML entities (&amp; -> &), invisible/zero-width and control characters, Unicode NFC
  (one form for accented letters), broken-encoding repair with ftfy if any, extra spaces.
  Curly quotes and real accents (e.g. "BRANDÃO") are kept as they are.
- tags: lower-case, no empty or repeated tags, every tag must be in the official MTG-Jamendo
  vocabulary. A missing genre is filled only from Jamendo's own raw tags (mapped with tag_map.json)
  when the mapped tag is in the official genre vocabulary; otherwise genres stay [] and
  genre_status = "missing".
- duplicates: songs with the same normalised title + artist get a dup_group. Same album and
  duration within 2 s -> "likely_same_recording"; otherwise -> "different_version". All are kept.
- URLs: must be jamendo.com/track/<number> with the number equal to the track ID; upgraded to https.
"""
import argparse, collections, html, json, os, re, unicodedata

try:
    import ftfy
except ImportError:
    ftfy = None

INVISIBLE = re.compile(r"[​‌‍‎‏⁠﻿­]")


def clean_text(v):
    v = html.unescape(html.unescape(v or ""))
    if ftfy:
        v = ftfy.fix_text(v, uncurl_quotes=False, fix_latin_ligatures=False, fix_character_width=False,
                          normalization="NFC")
    v = INVISIBLE.sub("", v)
    v = "".join(c if unicodedata.category(c)[0] != "C" else " " for c in v)
    v = unicodedata.normalize("NFC", v)
    return re.sub(r"\s+", " ", v).strip()


def dup_key(v):
    v = unicodedata.normalize("NFKD", v.casefold())
    v = "".join(c for c in v if not unicodedata.combining(c))
    return re.sub(r"[^\w]+", " ", v).strip()


def read_tags(path, prefix):
    out = {}
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            out[p[0]] = (float(p[4]), [t.split("---", 1)[1] for t in p[5:] if t.startswith(prefix + "---")])
    return out


def clean_tags(tags, vocab):
    seen, out, bad = set(), [], []
    for t in tags:
        t = t.strip().lower()
        if not t or t in seen:
            continue
        seen.add(t)
        (out if t in vocab else bad).append(t)
    return out, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=".")
    ap.add_argument("--out", default="jamendo_catalogue.jsonl")
    ap.add_argument("--report", default="catalogue_report.json")
    a = ap.parse_args()
    P = lambda n: os.path.join(a.src, n)

    mood = read_tags(P("autotagging_moodtheme.tsv"), "mood/theme")
    genre = read_tags(P("autotagging_genre.tsv"), "genre")
    raw_genre = {k: v[1] for k, v in read_tags(P("raw_30s.tsv"), "genre").items()}
    tag_map = json.load(open(P("tag_map.json"), encoding="utf-8"))["genre"]
    mood_vocab = {t for _, ts in mood.values() for t in ts}
    genre_vocab = {t for _, ts in genre.values() for t in ts}

    meta = {}
    with open(P("raw.meta.tsv"), encoding="utf-8") as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= len(head):
                meta[p[0]] = dict(zip(head, p))

    rep = collections.Counter()
    rows = []
    for tid, (dur, moods) in mood.items():
        m = meta.get(tid)
        if not m:
            rep["dropped_no_metadata"] += 1
            continue
        raw = {"title": m["TRACK_NAME"], "artist": m["ARTIST_NAME"], "album": m["ALBUM_NAME"]}
        fixed = {k: clean_text(v) for k, v in raw.items()}
        for k in raw:
            if fixed[k] != raw[k]:
                rep[f"text_fixed_{k}"] += 1
        if not fixed["title"] or not fixed["artist"]:
            rep["dropped_empty_title_or_artist"] += 1
            continue

        moods, bad_m = clean_tags(moods, mood_vocab)
        genres, bad_g = clean_tags(genre.get(tid, (0, []))[1], genre_vocab)
        rep["invalid_tags_removed"] += len(bad_m) + len(bad_g)
        genre_status = "ok"
        if not genres:
            mapped = [tag_map.get(t, t) for t in raw_genre.get(tid, [])]
            genres, _ = clean_tags(mapped, genre_vocab)
            genre_status = "filled_from_raw_tags" if genres else "missing"
            rep["genre_" + genre_status] += 1
        if not moods:
            rep["dropped_no_valid_mood"] += 1
            continue

        url = m["URL"].strip()
        mt = re.fullmatch(r"https?://(?:www\.)?jamendo\.com/track/(\d+)(?:/.*)?", url)
        url_ok = bool(mt) and int(mt.group(1)) == int(tid.split("_")[1])
        if url_ok:
            url = f"https://www.jamendo.com/track/{int(mt.group(1))}"
        else:
            rep["url_invalid"] += 1
        if not (0 < dur < 4 * 3600):
            rep["duration_invalid"] += 1

        rows.append({"track_id": tid, **fixed, "duration_s": dur, "moods": moods, "genres": genres,
                     "genre_status": genre_status, "url": url, "url_ok": url_ok})


    groups = collections.defaultdict(list)
    for r in rows:
        groups[(dup_key(r["title"]), dup_key(r["artist"]))].append(r)
    gid = 0
    for members in groups.values():
        if len(members) < 2:
            for r in members:
                r["dup_group"], r["dup_status"] = None, "unique"
            continue
        gid += 1
        for r in members:
            same = [o for o in members if o is not r and dup_key(o["album"]) == dup_key(r["album"])
                    and abs(o["duration_s"] - r["duration_s"]) <= 2]
            r["dup_group"] = f"dup_{gid:04d}"
            r["dup_status"] = "likely_same_recording" if same else "different_version"
            rep["dup_" + r["dup_status"]] += 1
    rep["dup_groups"] = gid

    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep["songs"] = len(rows)
    json.dump(dict(rep), open(a.report, "w"), indent=2)
    print(json.dumps(dict(sorted(rep.items())), indent=2))


if __name__ == "__main__":
    main()
