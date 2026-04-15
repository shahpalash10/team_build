# 🧬 EEG Emotion Detection: Team Web Interface

Welcome to the team-ready version of the EEG Emotion Detection pipeline. This folder contains a self-contained, production-ready web interface (Frontend + Backend) for real-time EEG emotion prediction.

## 🚀 Quick Start (Easiest Way)

The fastest way to get everything running is using the provided `start.sh` script.

```bash
# 1. Enter the folder
cd for_team

# 2. Make the script executable
chmod +x start.sh

# 3. Run it!
./start.sh
```

**What this script does:**
- Checks for Node.js and Python 3.11+.
- Installs all dependencies (`npm install` and `pip install`).
- Creates a local `.env` file from `.env.example`.
- Starts the **Backend** (port 8080).
- Starts the **Frontend** (port 3000).

---

## 🛠️ Manual Setup

If you prefer to run components separately:

### 1. Prerequisites
- **Node.js 18+**
- **Python 3.11+**

### 2. Backend Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Start the server
python backend/server.py
```
*The backend will be available at `http://localhost:8080`*

### 3. Frontend Setup
```bash
# Install dependencies
npm install

# Start development server
npm run dev
```
*The interface will be available at `http://localhost:3000`*

---

## 📁 Project Structure

```
for_team/
├── src/                  # React Frontend (Vite + Tailwind)
│   ├── components/       # UI Components (EEGCapture, WebRTCClient, etc.)
│   ├── App.jsx           # Main application entry
│   └── index.jsx
├── backend/              # Python WebRTC & Inference Server
│   ├── server.py         # Signaling & WebRTC logic
│   ├── emotion_predictor.py # PyTorch model wrapper
│   └── ...               # Helper modules
├── emotion_models_real/  # Trained PyTorch models (.pt files)
├── pca_transformers.joblib # Trained PCA for feature reduction
├── index.html            # Web entry point
├── package.json          # Frontend dependencies
├── requirements.txt      # Backend dependencies
├── vite.config.js        # Vite configuration (with proxy to backend)
└── start.sh              # One-click startup script
```

---

## 💡 Key Features for the Team

1.  **WebRTC Data Streaming**: Uses DataChannels for ultra-low latency EEG streaming (no video/audio overhead).
2.  **Live Visualization**: Real-time charts for Arousal, Valence, and Expectation scores.
3.  **Simulated Data Mode**: No physical device? Toggle "Simulated" in the UI to test the full pipeline with synthetic EEG features.
4.  **Automatic PCA**: The backend automatically handles the 1401 → 5 dimension reduction using the provided joblib file.
5.  **Proxy Ready**: The Vite server is pre-configured to proxy `/api` calls to the local backend.

## 🧪 Testing the Interface

1.  Open `http://localhost:3000`.
2.  Click **"▶ Start Session"**.
3.  Select **"Simulated"** data source.
4.  You should see the "Connection Status" turn green and live charts beginning to populate with predictions from the backend.

## ❓ Troubleshooting

-   **Backend doesn't start**: Ensure you have `python3` installed and all packages from `requirements.txt` are installed.
-   **Frontend doesn't connect**: Check if the backend is running at `http://localhost:8080`. You can verify by visiting `http://localhost:8080/api/health` in your browser.
-   **Missing Models**: Verify that `emotion_models_real/` contains the `.pt` files and `pca_transformers.joblib` is in the root of the `for_team/` folder.

---

**Happy Coding!** 🚀
