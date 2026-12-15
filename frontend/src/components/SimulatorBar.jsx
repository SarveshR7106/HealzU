import React, { useEffect, useState } from "react";
import { Mic, Play, RadioTower, Square } from "lucide-react";

const SCENARIOS = [
  { id: "normal", label: "Normal Baseline", style: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/20" },
  { id: "mild_discomfort", label: "Mild Discomfort", style: "border-amber-500/30 bg-amber-500/10 text-amber-300 hover:bg-amber-500/20" },
  { id: "whimper_distress", label: "Whimper + Pain", style: "border-orange-500/40 bg-orange-500/15 text-orange-300 hover:bg-orange-500/25" },
  { id: "sensor_anomaly", label: "Sensor Anomaly", style: "border-fuchsia-500/40 bg-fuchsia-500/15 text-fuchsia-300 hover:bg-fuchsia-500/25" },
  { id: "distress_high", label: "High Distress (Alert)", style: "border-rose-500/40 bg-rose-500/15 text-rose-300 hover:bg-rose-500/25" },
  { id: "missing_camera", label: "Missing ESP32-CAM", style: "border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700" },
  { id: "missing_wearable", label: "Missing Wearable", style: "border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700" },
];

export default function SimulatorBar({ onSimulateStep, onSimulateAudio }) {
  const [autoMode, setAutoMode] = useState(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!autoMode) return;
    const timer = setInterval(() => {
      onSimulateStep(autoMode);
    }, 1000);
    return () => clearInterval(timer);
  }, [autoMode, onSimulateStep]);

  const handleSingle = async (scenario) => {
    setBusy(true);
    try {
      await onSimulateStep(scenario);
    } finally {
      setBusy(false);
    }
  };

  const handleAudio = async (kind) => {
    if (!onSimulateAudio) return;
    setBusy(true);
    try {
      await onSimulateAudio(kind);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800/90 bg-slate-900/60 px-4 py-2.5">
      <div className="flex items-center gap-2 text-xs text-slate-300">
        <RadioTower className="h-4 w-4 text-cyan-400" />
        <span className="font-semibold">Software Simulator (All 4 ML Pipelines):</span>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        {SCENARIOS.map((sc) => (
          <button
            key={sc.id}
            type="button"
            disabled={busy}
            onClick={() => handleSingle(sc.id)}
            className={`rounded-lg border px-2.5 py-1 text-xs font-medium transition disabled:opacity-50 ${sc.style}`}
          >
            {sc.label}
          </button>
        ))}

        {onSimulateAudio && (
          <>
            <button
              type="button"
              disabled={busy}
              onClick={() => handleAudio("whimper")}
              className="inline-flex items-center gap-1 rounded-lg border border-violet-500/40 bg-violet-500/15 px-2.5 py-1 text-xs font-medium text-violet-200 hover:bg-violet-500/25 disabled:opacity-50"
            >
              <Mic className="h-3 w-3" />
              Test Whimper Audio
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => handleAudio("labored_breathing")}
              className="inline-flex items-center gap-1 rounded-lg border border-sky-500/40 bg-sky-500/15 px-2.5 py-1 text-xs font-medium text-sky-200 hover:bg-sky-500/25 disabled:opacity-50"
            >
              <Mic className="h-3 w-3" />
              Test Labored Breath
            </button>
          </>
        )}

        <button
          type="button"
          onClick={() => setAutoMode((prev) => (prev ? null : "distress_high"))}
          className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
            autoMode
              ? "border-rose-500/50 bg-rose-600 text-white"
              : "border-cyan-500/40 bg-cyan-500/15 text-cyan-200 hover:bg-cyan-500/25"
          }`}
        >
          {autoMode ? <Square className="h-3 w-3" /> : <Play className="h-3 w-3" />}
          {autoMode ? "Stop 1Hz Stream" : "Stream Distress 1Hz"}
        </button>
      </div>
    </div>
  );
}
