import React, { useState } from "react";
import { Camera, CameraOff, Eye, PersonStanding, RefreshCw, Smile } from "lucide-react";
import { FLASK_SERVER_URL } from "../config.js";

function VisionStat({ label, value, highlight }) {
  return (
    <div className="rounded-lg border border-slate-800/90 bg-slate-950/70 px-3 py-2">
      <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
        {label}
      </div>
      <div className={`mt-0.5 text-xs font-semibold ${highlight || "text-slate-100"}`}>
        {value ?? "—"}
      </div>
    </div>
  );
}

export default function LiveCameraPanel({ cameraMeta, quality, latestSample }) {
  const [streamNonce, setStreamNonce] = useState(0);
  const [imgError, setImgError] = useState(false);

  const cameraOnline = Boolean(quality?.camera_online || cameraMeta?.connected);
  const feedUrl = `${FLASK_SERVER_URL}/api/video_feed?v=${streamNonce}`;
  const s = latestSample || {};

  const postureColor =
    s.posture_label === "LYING DOWN"
      ? "text-sky-300"
      : s.posture_label === "SITTING"
        ? "text-emerald-300"
        : s.posture_label === "STANDING"
          ? "text-amber-300"
          : "text-slate-400";

  const movementColor =
    s.movement_status === "SUDDEN"
      ? "text-rose-300"
      : s.movement_status === "NORMAL"
        ? "text-emerald-300"
        : "text-slate-300";

  const emotionColor =
    s.emotion_label === "pain_distress" || s.emotion_label === "distress_vocalizing"
      ? "text-rose-300"
      : s.emotion_label === "anxious_tense" || s.emotion_label === "drowsy_fatigue"
        ? "text-amber-300"
        : "text-cyan-300";

  return (
    <div className="flex flex-col rounded-xl border border-slate-800 bg-slate-900/85 p-4">
      <div className="mb-3 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          {cameraOnline ? (
            <Camera className="h-4 w-4 text-emerald-400" />
          ) : (
            <CameraOff className="h-4 w-4 text-amber-400" />
          )}
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              Live Bedside Camera View (Posture + Face & Emotion AI)
            </h3>
            <p className="text-[11px] text-slate-400">
              Source: {String(cameraMeta?.stream_url ?? "0") === "0" ? "Laptop Webcam (0)" : cameraMeta?.stream_url} •{" "}
              Mode: {cameraMeta?.backend || "initializing"}
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => {
            setImgError(false);
            setStreamNonce((n) => n + 1);
          }}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-700"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Reconnect View
        </button>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="relative flex min-h-[220px] items-center justify-center overflow-hidden rounded-lg border border-slate-800 bg-slate-950 lg:col-span-7">
          {cameraOnline && !imgError ? (
            <img
              src={feedUrl}
              alt="HealzU live bedside camera feed"
              onError={() => setImgError(true)}
              className="max-h-72 w-full object-contain"
            />
          ) : (
            <div className="p-6 text-center text-xs text-slate-400">
              <CameraOff className="mx-auto mb-2 h-8 w-8 text-slate-600" />
              <p className="font-medium text-slate-300">Camera Preview Waiting for Live Frames</p>
              <p className="mt-1 text-[11px] text-slate-500">
                Make sure <code>python app.py</code> is running with <code>ESP32_CAM_STREAM_URL=0</code> (laptop webcam) or your ESP32-CAM IP, then click Reconnect View.
              </p>
            </div>
          )}
        </div>

        <div className="flex flex-col justify-between gap-3 lg:col-span-5">
          <div>
            <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-emerald-300">
              <PersonStanding className="h-4 w-4" />
              Posture & Movement (HealzU_movement)
            </div>
            <div className="grid grid-cols-2 gap-2">
              <VisionStat label="Posture" value={s.posture_label || "UNKNOWN"} highlight={postureColor} />
              <VisionStat label="Movement" value={s.movement_status || "UNKNOWN"} highlight={movementColor} />
              <VisionStat
                label="Torso Angle"
                value={s.torso_angle !== null && s.torso_angle !== undefined ? `${s.torso_angle}°` : "—"}
              />
              <VisionStat
                label="Knee Angle"
                value={s.knee_angle !== null && s.knee_angle !== undefined ? `${s.knee_angle}°` : "—"}
              />
            </div>
          </div>

          <div>
            <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-cyan-300">
              <Smile className="h-4 w-4" />
              Face, Emotion & Fatigue (healzu_proj)
            </div>
            <div className="grid grid-cols-2 gap-2">
              <VisionStat label="Emotion" value={s.emotion_label || "neutral"} highlight={emotionColor} />
              <VisionStat label="Expression" value={s.dominant_expression || "unknown"} />
              <VisionStat
                label="Eye Fatigue / PERCLOS"
                value={
                  s.fatigue_score !== null && s.fatigue_score !== undefined
                    ? `${s.fatigue_score}% (${s.perclos ?? 0}%)`
                    : "—"
                }
              />
              <VisionStat
                label="EAR / Microsleeps"
                value={
                  s.ear !== null && s.ear !== undefined
                    ? `${s.ear} / ${s.microsleep_count ?? 0}`
                    : "—"
                }
              />
              <VisionStat
                label="Gaze / Attention"
                value={
                  s.attention_score !== null && s.attention_score !== undefined
                    ? `${s.gaze_direction || "CENTER"} (${s.attention_score}%)`
                    : s.gaze_direction || "—"
                }
              />
              <VisionStat
                label="Head Pose / Motion"
                value={
                  s.head_motion !== null && s.head_motion !== undefined
                    ? `${s.head_direction || "CENTER"} (${s.head_motion})`
                    : s.head_direction || "—"
                }
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
