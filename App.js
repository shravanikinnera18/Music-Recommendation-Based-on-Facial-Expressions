import React, { useState } from "react";

// Must match the port in backend.py
const API_URL = "http://127.0.0.1:5001";

const EMOTION_EMOJI = {
  Angry: "😠",
  Disgust: "🤢",
  Fear: "😨",
  Happy: "😄",
  Neutral: "😐",
  Sad: "😢",
  Surprise: "😲",
};

const styles = {
  page: {
    fontFamily: "Arial, sans-serif",
    background: "#f2f4f8",
    minHeight: "100vh",
    padding: "30px",
    textAlign: "center",
    boxSizing: "border-box",
  },
  card: {
    maxWidth: "600px",
    margin: "40px auto",
    padding: "30px",
    background: "white",
    borderRadius: "12px",
    boxShadow: "0 3px 12px rgba(0,0,0,0.1)",
  },
  button: {
    padding: "12px 25px",
    color: "white",
    border: "none",
    borderRadius: "6px",
    fontSize: "16px",
  },
  emotion: { fontSize: "25px", fontWeight: "bold", margin: "15px" },
  confidence: { color: "#555" },
  list: { textAlign: "left", lineHeight: 1.6, paddingLeft: "20px" },
  item: { marginBottom: "12px" },
  artist: { color: "#555" },
  link: {
    color: "#007bff",
    textDecoration: "none",
    marginRight: "12px",
    fontSize: "14px",
  },
  error: { color: "red" },
};

function App() {
  const [emotion, setEmotion] = useState("");
  const [confidence, setConfidence] = useState(null);
  const [songs, setSongs] = useState([]);
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  const detectEmotion = async () => {
    setLoading(true);
    setError("");
    setMessage("");
    setEmotion("");
    setConfidence(null);
    setSongs([]);

    try {
      const response = await fetch(`${API_URL}/scan-emotion`, {
        cache: "no-store",
      });

      const data = await response.json();

      if (!response.ok || data.error) {
        throw new Error(data.error || "Something went wrong.");
      }

      // No face detected: backend returns emotion = null
      if (!data.emotion) {
        setMessage(data.message || "No face detected. Please try again.");
        return;
      }

      setEmotion(data.emotion);
      setConfidence(data.confidence);
      setSongs(Array.isArray(data.songs) ? data.songs : []);
    } catch (err) {
      if (err.message === "Failed to fetch") {
        setError(
          "Cannot reach the server. Is backend.py running on port 5001?"
        );
      } else {
        setError(err.message);
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={styles.page}>
      <div style={styles.card}>
        <h1>Emotion-Based Music Recommender</h1>

        <p>
          Look at your camera, and we'll detect your facial expression and
          recommend music.
        </p>

        <button
          onClick={detectEmotion}
          disabled={loading}
          style={{
            ...styles.button,
            background: loading ? "#999" : "#007bff",
            cursor: loading ? "not-allowed" : "pointer",
          }}
        >
          Detect Emotion &amp; Get Songs
        </button>

        {loading && (
          <p>Detecting emotion... Please look at the camera.</p>
        )}

        {error && <p style={styles.error}>Error: {error}</p>}

        {message && <p>{message}</p>}

        {emotion && (
          <div>
            <h2>Detected Emotion</h2>

            <div style={styles.emotion}>
              {EMOTION_EMOJI[emotion] || ""} {emotion}
            </div>

            <p style={styles.confidence}>Confidence: {confidence}%</p>

            <h2>Recommended Songs</h2>

            {songs.length === 0 ? (
              <p>No songs received. Please check the Flask terminal.</p>
            ) : (
              <ul style={styles.list}>
                {songs.map((song, index) => (
                  <li key={index} style={styles.item}>
                    <strong>{song.title || song.name}</strong>
                    <span style={styles.artist}> by {song.artist}</span>

                    <div>
                      {(song.youtube_url || song.url) && (
                        <a
                          href={song.youtube_url || song.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          style={styles.link}
                        >
                          ▶ YouTube
                        </a>
                      )}

                      {song.spotify_url && (
                        <a
                          href={song.spotify_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          style={styles.link}
                        >
                          ♫ Spotify
                        </a>
                      )}
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export default App;