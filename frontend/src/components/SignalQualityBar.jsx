import React from "react";
import {
  Activity,
  AlertTriangle,
  Camera,
  CameraOff,
  Database,
  Radio,
  Wifi,
  WifiOff,
} from "lucide-react";

export default function SignalQualityBar({
  socketConnected,
  quality,
  cameraMeta,
  healthInfo,
  distressState,
}) {
  const wearableOnline = Boolean(quality?.wearable_online);
  const cameraOnline = Boolean(quality?.camera_online || cameraMeta?.connected);
  const csvReady = healthInfo?.csv_storage_ready !== false;
  const flags = quality?.signal_quality_flags || "INITIALIZING";
  const modelsStatus = healthInfo?.models_status || {};
  const sensorModelCount = (modelsStatus.sensor_anomaly_models || []).length;

  const stateStyle = {
    NORMAL: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
    MILD_DISCOMFORT: "bg-amber-500/15 text-amber-300 border-amber-500/30",
    DISTRESS_HIGH: "bg-rose-500/20 text-rose-300 border-rose-500/40 animate-pulse",
    MISSING_DATA: "bg-slate-700/40 text-slate-300 border-slate-600",
  }[distressState || "MISSING_DATA"];

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/90 px-4 py-3">
        <div className="flex flex-wrap items-center gap-2.5">
          {/* SocketIO Link */}
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium ${
              socketConnected
                ? "border-cyan-500/30 bg-cyan-500/10 text-cyan-300"
                : "border-rose-500/30 bg-rose-500/10 text-rose-300"
            }`}
          >
            {socketConnected ? <Wifi className="h-3.5 w-3.5" /> : <WifiOff className="h-3.5 w-3.5" />}
            Flask Socket {socketConnected ? "Live" : "Disconnected"}
          </span>

          {/* Wearable ESP32 Node */}
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium ${
              wearableOnline
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                : "border-amber-500/30 bg-amber-500/10 text-amber-300"
            }`}
          >
            <Radio className="h-3.5 w-3.5" />
            Wearable ESP32: {wearableOnline ? "Online" : "Offline"}
          </span>

          {/* Mounted ESP32-CAM Node */}
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium ${
              cameraOnline
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                : "border-amber-500/30 bg-amber-500/10 text-amber-300"
            }`}
            title={cameraMeta?.stream_url || "ESP32-CAM Stream"}
          >
            {cameraOnline ? <Camera className="h-3.5 w-3.5" /> : <CameraOff className="h-3.5 w-3.5" />}
            ESP32-CAM: {cameraOnline ? `Streaming (${cameraMeta?.fps || 0} FPS)` : "Offline"}
          </span>

          {/* CSV 5-Min Archive Tier */}
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium ${
              csvReady
                ? "border-indigo-500/30 bg-indigo-500/10 text-indigo-300"
                : "border-slate-700 bg-slate-800 text-slate-400"
            }`}
          >
            <Database className="h-3.5 w-3.5" />
            CSV 5-Min Archive: {csvReady ? "Active (Zero-DB)" : "Checking"}
          </span>

          {/* Integrated ML Pipeline Badges */}
          <span className="inline-flex items-center gap-1.5 rounded-full border border-cyan-500/25 bg-cyan-500/10 px-2.5 py-1 text-[11px] font-medium text-cyan-200">
            ML Stack: Pose+Face • Audio ({modelsStatus.audio_backend === "yamnet_tflite" ? "YAMNet" : "DSP"}) • Sensor ({sensorModelCount})
          </span>
        </div>

        {/* Current Fused State */}
        <div className="flex items-center gap-2">
          <span className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold ${stateStyle}`}>
            <Activity className="h-3.5 w-3.5" />
            State: {distressState || "AWAITING TELEMETRY"}
          </span>
        </div>
      </div>

      {/* Missing-Data Indicator Banner */}
      {flags !== "OK" && flags !== "INITIALIZING" && (
        <div className="flex items-center justify-between gap-2 rounded-lg border border-amber-500/30 bg-amber-950/30 px-4 py-2 text-xs text-amber-200">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
            <span>
              <strong>Partial/Missing Signal Notice:</strong> {flags.replaceAll("|", " • ")}. Fusion continues
              using available modalities with adjusted uncertainty.
            </span>
          </div>
          {cameraMeta?.last_error && !cameraOnline && (
            <span className="hidden text-amber-300/80 md:inline">{cameraMeta.last_error}</span>
          )}
        </div>
      )}
    </div>
  );
}
