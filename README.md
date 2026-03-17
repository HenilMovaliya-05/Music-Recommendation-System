# 🎵 Music Recommendation System

A content-based music recommendation system that suggests similar songs using a **K-Nearest Neighbors (KNN)** algorithm with **Cosine Similarity**. Built with a Python/Flask ML backend, Node.js/Express API server, MongoDB database, and a vanilla HTML/CSS/JavaScript frontend.

---

## 📌 Table of Contents

- [Features](#-features)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [How the ML Model Works](#-how-the-ml-model-works)
- [Dataset](#-dataset)
- [Installation & Setup](#-installation--setup)
- [Environment Variables](#-environment-variables)
- [API Overview](#-api-overview)

---

## ✨ Features

- 🔍 **Song Search** — Search any song from a dataset of ~498,000 tracks
- 🎯 **Smart Recommendations** — Get 5 similar songs powered by KNN + Cosine Similarity
- 🔐 **User Authentication** — Signup & Login with JWT-based auth
- 📋 **Playlist Management** — Create and manage personal playlists
- 🕓 **Listening History** — Automatically tracks songs you've searched or played
- 🎨 **Clean UI** — Simple and responsive interface built with HTML, CSS & JavaScript

---

## 📁 Project Structure

```
music-recommendation-system/
│
├── backend/                        # Node.js + Flask backend
│   ├── model/
│   │   ├── music_recommendation_model_1.pkl   # Trained KNN model
│   │   ├── preprocessor.pkl                   # Fitted feature preprocessor
│   │   └── recommend_service.py               # Flask recommendation API
│   ├── .env                        # Environment variables
│   ├── Complete_Dataset.csv        # Full music dataset (~498k songs)
│   ├── DatabaseConnection.js       # MongoDB connection
│   ├── server.js                   # Express server (auth, playlist, history)
│   ├── update_history.js           # History tracking logic
│   └── package.json
│
├── frontend/                       # HTML/CSS/JS frontend
│
├── Model Creation/                 # Jupyter notebooks & model training
│   ├── On Complete Dataset/
│   │   ├── Music_recommender.ipynb # Main model training notebook
│   │   ├── fetching_url.ipynb      # Album art URL fetching
│   │   └── artifacts/              # Annoy index artifacts
│   ├── Dataset/
│   ├── Files/
│   └── Model/
│       ├── preprocessor.pkl
│       └── music_recommendation_model_1.pkl
│
├── models/                         # Mongoose schemas
├── routes/                         # Express route handlers
└── node_modules/
```

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| ML Model | Python, scikit-learn, KNN (NearestNeighbors) |
| ML Server | Flask (port `5001`) |
| Feature Engineering | pandas, numpy, StandardScaler, OneHotEncoder, TruncatedSVD |
| Model Serialization | joblib / pickle |
| API Server | Node.js, Express.js |
| Database | MongoDB (Mongoose) |
| Auth | JWT (JSON Web Tokens) |
| Frontend | HTML, CSS, JavaScript (Vanilla) |

---

## 🤖 How the ML Model Works

### 1. Feature Engineering

The dataset features are split into three groups and preprocessed using a `ColumnTransformer` pipeline:

| Feature Type | Columns | Transformation |
|---|---|---|
| **Categorical** | Genre, emotion, Key, Time signature | OneHotEncoding → TruncatedSVD (50 components) |
| **Numeric** | Tempo, loudness, Popularity, Energy, Danceability, Positiveness, Speechiness, Liveness, Acousticness, Instrumentalness | StandardScaler |
| **Binary** | Good for Party, Work/Study, Exercise, Running, Driving, Relaxation, Yoga, Social Gatherings, Morning Routine | Passthrough |

This produces a **70-dimensional feature vector** per song.

### 2. KNN Model

```
Algorithm : Brute Force
Metric    : Cosine Similarity
Neighbors : 6 (returns top 5 excluding the query song)
Dataset   : 497,962 songs
```

### 3. Recommendation Flow

```
User searches a song
        ↓
Node.js server receives request
        ↓
Calls Flask /recommend endpoint (port 5001)
        ↓
Flask loads KNN model + preprocessor
        ↓
Transforms song features → 70D vector
        ↓
KNN finds top 5 nearest neighbors (cosine similarity)
        ↓
Returns: song title, artist, genre, similarity score, album art
        ↓
Frontend displays recommendations
```

### 4. Similarity Score

Cosine similarity is derived from the KNN distance:

```
similarity = 1 - cosine_distance
```

A score close to `1.0` means the songs are very similar in terms of audio features, mood, genre, and context.

---

## 📊 Dataset

The custom `Complete_Dataset.csv` contains **~498,000 songs** with **40 columns**:

| Column | Description |
|---|---|
| `song` | Song title |
| `Artist(s)` | Artist name(s) |
| `Genre` | Music genre |
| `emotion` | Detected emotion (joy, sadness, anger, fear, love) |
| `Album` | Album name |
| `Key` | Musical key (e.g., A min, D maj) |
| `Tempo` | Normalized BPM |
| `Time signature` | Beat structure (e.g., 4/4) |
| `Explicit` | Explicit content flag |
| `seccond` | Song duration in seconds |
| `loudness_boxcox` | Box-Cox transformed loudness |
| `Popularity_minmax` | Min-max normalized popularity |
| `Energy_minmax` | Min-max normalized energy |
| `Danceability` | Danceability score |
| `Positiveness` | Valence/positiveness score |
| `Speechiness` | Speech content score |
| `Liveness` | Live performance probability |
| `Acousticness` | Acoustic vs electric score |
| `Instrumentalness` | Instrumental content score |
| `Good for Party/Work/Exercise...` | Binary context flags (9 columns) |
| `image_url` | Album art URL |
| `Similar Song 1/2/3` | Precomputed similar songs |
| `Similarity Score 1/2/3` | Precomputed similarity scores |

---

## ⚙️ Installation & Setup

### Prerequisites

- Node.js >= 16
- Python >= 3.10
- MongoDB (local or Atlas)
- pip

### 1. Clone the repository

```bash
git clone https://github.com/your-username/music-recommendation-system.git
cd music-recommendation-system
```

### 2. Setup Node.js Backend

```bash
cd backend
npm install
```

### 3. Setup Python (Flask) Environment

```bash
pip install flask scikit-learn pandas numpy joblib
```

### 4. Configure Environment Variables

Create a `.env` file inside the `backend/` folder (see [Environment Variables](#-environment-variables) section).

### 5. Start Flask Recommendation Server

```bash
cd backend/model
python recommend_service.py
# Runs on http://localhost:5001
```

### 6. Start Node.js Server

```bash
cd backend
node server.js
# Runs on http://localhost:3000 (or your configured port)
```

### 7. Open Frontend

Open `frontend/index.html` in your browser or serve it with a static server.

---

## 🔑 Environment Variables

Create a `.env` file in the `backend/` directory:

```env
MONGO_URI=your_mongodb_connection_string
JWT_SECRET=your_jwt_secret_key
PORT=3000
FLASK_URL=http://localhost:5001
```

---

## 🔗 API Overview

### Flask Recommendation API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/recommend` | Returns top 5 similar songs |

**Request Body:**
```json
{
  "song": "Shape of You",
  "n": 5
}
```

**Response:**
```json
{
  "success": true,
  "songs": [
    {
      "title": "My Rules",
      "artist": "Jadagrace",
      "genre": "hip hop",
      "similarity": 0.874822,
      "albumArt": "https://..."
    }
  ]
}
```

### Node.js / Express API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/auth/signup` | Register new user |
| `POST` | `/api/auth/login` | Login and get JWT token |
| `GET` | `/api/playlist` | Get user's playlists |
| `POST` | `/api/playlist` | Create/update playlist |
| `GET` | `/api/history` | Get listening history |
| `POST` | `/api/history` | Update listening history |

---
