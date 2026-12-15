# HealzU: Integrated Multimodal Patient Monitoring & Distress Detection

HealzU unifies five subsystems into one cohesive real-time bedside monitoring platform:

1. **Core Platform & Dashboard (`HealzU`)**: Flask + Flask-SocketIO backend, zero-database local CSV/JSON/Markdown storage (`CSVLogger`, `LocalStore`, `StateManager`), multimodal `FusionEngine`, `AdaptionService`, `GeminiService`, `ElevenLabsService`, and the React + Tailwind Caregiver Dashboard (`frontend/`).
2. **Posture & Movement AI (`HealzU_movement`)**: `backend/models/posture_movement.py` + `pose_landmarker_lite.task` classifying posture (`LYING DOWN`, `SITTING`, `STANDING`, `UNKNOWN`), torso/knee angles, movement intensity (`STILL`, `NORMAL`, `SUDDEN`), and `pose_agitation_score`.
3. **Face, Emotion, Fatigue & Gaze AI (`healzu_proj`)**: `backend/models/face_analytics/` + `face_landmarker.task` combining 52 facial blendshapes with 478-landmark geometry, `BlinkTracker` (EAR, PERCLOS, fatigue score, microsleeps), `GazeTracker` (gaze direction, attention), and 3D `HeadPose` (`Pitch`, `Yaw`, `Roll`, head motion) to output `face_distress_score`, `dominant_expression`, and `emotion_label`.
4. **Audio Distress & Whimpering Classifier (`HealzU_Audio_ML`)**: `backend/models/audio_distress.py` + `yamnet.tflite` + `yamnet_class_map.csv` (with automatic SciPy/NumPy DSP spectral fallback when TFLite runtime is absent) classifying audio into `distress_vocalization` (`whimper`, `cry`, `moan`, `distress_call`), `breathing_labored`, `normal_speech`, and `ambient_silence`.
5. **Sensor Anomaly ML (`Health Monitor`)**: `backend/services/sensor_anomaly_service.py` + `backend/models/health_monitor/*.joblib` (+ optional `shared_multitask_lstm.keras`) running Random Forest / Decision Tree models + clinical screening rules across 19 wearable sensor features (`physiological_state`, `movement_state`, `audio_state`, `sensor_anomaly_score`, `anomaly_flags`).

---

## Quick Start

### 1. Backend
```powershell
cd HealzU\backend
pip install -r requirements.txt
python app.py
```
> Note: Even without `flask-socketio`, `mediapipe`, or `ai-edge-litert` installed, the backend runs cleanly in REST + OpenCV/DSP/scikit-learn mode and serves the built React dashboard at `http://localhost:5000`.

### 2. Frontend (Dev Mode or Built Bundle)
- **Built-in Production Bundle**: Already built in `HealzU/frontend/dist/` and served directly by Flask at `http://localhost:5000`.
- **Vite Dev Server**:
```powershell
cd HealzU\frontend
npm run dev
```
Open `http://localhost:5173` (or `http://localhost:5000`).

### 3. Run Integrated Tests
```powershell
cd HealzU\backend
python -m unittest discover -s tests -v
```
