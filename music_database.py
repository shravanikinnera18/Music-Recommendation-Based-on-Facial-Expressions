import random
from urllib.parse import quote_plus

# ----------------------------------
# Song library
# ----------------------------------
# Each emotion maps to songs meant to fit or gently improve that mood.
# To change the behaviour (e.g. match anger instead of calming it),
# just edit the lists below. Add songs in any language.

SONGS_BY_EMOTION = {
    "Happy": [
        ("Happy", "Pharrell Williams"),
        ("Can't Stop the Feeling!", "Justin Timberlake"),
        ("Good as Hell", "Lizzo"),
        ("Walking on Sunshine", "Katrina and the Waves"),
        ("Uptown Funk", "Mark Ronson ft. Bruno Mars"),
    ],
    "Sad": [
        ("Someone Like You", "Adele"),
        ("Fix You", "Coldplay"),
        ("Skinny Love", "Bon Iver"),
        ("Let Her Go", "Passenger"),
        ("Hallelujah", "Jeff Buckley"),
    ],
    "Angry": [
        ("Weightless", "Marconi Union"),
        ("Clair de Lune", "Claude Debussy"),
        ("Breathe Me", "Sia"),
        ("Holocene", "Bon Iver"),
        ("Orinoco Flow", "Enya"),
    ],
    "Fear": [
        ("Here Comes the Sun", "The Beatles"),
        ("Three Little Birds", "Bob Marley"),
        ("Count on Me", "Bruno Mars"),
        ("Brave", "Sara Bareilles"),
        ("Don't Worry, Be Happy", "Bobby McFerrin"),
    ],
    "Disgust": [
        ("Good Vibrations", "The Beach Boys"),
        ("Dreams", "Fleetwood Mac"),
        ("Sunflower", "Post Malone & Swae Lee"),
        ("Put Your Records On", "Corinne Bailey Rae"),
        ("Better Together", "Jack Johnson"),
    ],
    "Neutral": [
        ("Blinding Lights", "The Weeknd"),
        ("Shape of You", "Ed Sheeran"),
        ("Levitating", "Dua Lipa"),
        ("Perfect", "Ed Sheeran"),
        ("Counting Stars", "OneRepublic"),
    ],
    "Surprise": [
        ("Don't Stop Me Now", "Queen"),
        ("Mr. Blue Sky", "Electric Light Orchestra"),
        ("Shut Up and Dance", "Walk the Moon"),
        ("Dancing Queen", "ABBA"),
        ("September", "Earth, Wind & Fire"),
    ],
}

DEFAULT_EMOTION = "Neutral"


def _build_song(title, artist, emotion):
    query = quote_plus(f"{title} {artist}")

    return {
        "title": title,
        "artist": artist,
        "emotion": emotion,
        "youtube_url": f"https://www.youtube.com/results?search_query={query}",
        "spotify_url": f"https://open.spotify.com/search/{query}",
    }


def get_song_recommendations(emotion, count=5, shuffle=True):
    """
    Return a list of song dictionaries for the given emotion.

    Falls back to Neutral if the emotion is unknown.
    Each song has: title, artist, emotion, youtube_url, spotify_url.
    """

    if not emotion:
        emotion = DEFAULT_EMOTION

    # Case-insensitive lookup ("happy", "HAPPY", "Happy")
    key = str(emotion).strip().capitalize()

    if key not in SONGS_BY_EMOTION:
        key = DEFAULT_EMOTION

    songs = [
        _build_song(title, artist, key)
        for title, artist in SONGS_BY_EMOTION[key]
    ]

    if shuffle:
        random.shuffle(songs)

    return songs[:count]


if __name__ == "__main__":
    # Quick self-test: python music_database.py
    for name in SONGS_BY_EMOTION:
        result = get_song_recommendations(name)
        print(f"{name}: {len(result)} songs, first = {result[0]['title']}")