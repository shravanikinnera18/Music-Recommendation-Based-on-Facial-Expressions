from concurrent.futures import ThreadPoolExecutor

import requests

# ----------------------------------
# Adds a 30-second audio preview and album artwork to each song,
# using Apple's free iTunes Search API (no account or key needed).
# If anything fails, the song is returned unchanged (no play button,
# but the YouTube / Spotify links still work).
# ----------------------------------

ITUNES_URL = "https://itunes.apple.com/search"
REQUEST_TIMEOUT = 5

_cache = {}


def _pick_best(results, title):
    wanted = title.lower().strip()

    playable = [r for r in results if r.get("previewUrl")]

    if not playable:
        return None

    for item in playable:
        name = str(item.get("trackName", "")).lower()

        if wanted in name or name in wanted:
            return item

    return playable[0]


def _lookup(title, artist):
    key = (title.lower(), artist.lower())

    if key in _cache:
        return _cache[key]

    info = {"preview_url": None, "artwork": None}

    try:
        response = requests.get(
            ITUNES_URL,
            params={
                "term": f"{title} {artist}",
                "media": "music",
                "entity": "song",
                "limit": 5,
            },
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()

        item = _pick_best(response.json().get("results", []), title)

        if item:
            artwork = item.get("artworkUrl100") or ""

            info = {
                "preview_url": item.get("previewUrl"),
                "artwork": artwork.replace("100x100", "300x300") or None,
            }

    except Exception as error:
        print("iTunes lookup failed for", title, "-", repr(error))

    # Only remember successful lookups, so a temporary network
    # problem does not stick around.
    if info["preview_url"]:
        _cache[key] = info

    return info


def enrich_songs(songs):
    """Add preview_url and artwork to every song dictionary."""

    if not songs:
        return songs

    with ThreadPoolExecutor(max_workers=5) as pool:
        infos = list(
            pool.map(
                lambda song: _lookup(song["title"], song["artist"]),
                songs,
            )
        )

    for song, info in zip(songs, infos):
        song.update(info)

    return songs


if __name__ == "__main__":
    # Quick self-test: python itunes.py
    sample = [
        {"title": "Happy", "artist": "Pharrell Williams"},
        {"title": "Levitating", "artist": "Dua Lipa"},
    ]

    for song in enrich_songs(sample):
        print(song["title"], "->", song["preview_url"])