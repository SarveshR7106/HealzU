import React, { useEffect, useRef, useState } from "react";
import {
  AlertOctagon,
  CheckCircle2,
  Play,
  Volume2,
  VolumeX,
  XCircle,
} from "lucide-react";

export default function AlertBanner({
  alerts,
  onFeedback,
  autoPlayAudio,
  onToggleAutoPlay,
}) {
  const audioRef = useRef(null);
  const lastPlayedAlertRef = useRef(null);
  const [submittingId, setSubmittingId] = useState(null);

  const activeAlerts = (alerts || []).filter((a) => a.feedback === "pending");
  const latestAlert = activeAlerts[0] || alerts?.[0] || null;

  useEffect(() => {
    if (!latestAlert || !autoPlayAudio) return;
    if (
      latestAlert.feedback === "pending" &&
      lastPlayedAlertRef.current !== latestAlert.alert_id
    ) {
      lastPlayedAlertRef.current = latestAlert.alert_id;
      playAlertAudio(latestAlert);
    }
  }, [latestAlert, autoPlayAudio]);

  const playAlertAudio = (alertObj) => {
    const b64 = alertObj?.audio_base64;
    const mime = alertObj?.audio_mime_type || "audio/mpeg";
    const text = alertObj?.explanation || alertObj?.summary_explanation || "";

    if (b64) {
      try {
        const src = `data:${mime};base64,${b64}`;
        if (audioRef.current) {
          audioRef.current.src = src;
          audioRef.current.play().catch(() => {});
          return;
        }
      } catch {
        // Fall through to browser speech synthesis
      }
    }

    if (text && typeof window !== "undefined" && "speechSynthesis" in window) {
      try {
        window.speechSynthesis.cancel();
        const utter = new SpeechSynthesisUtterance(text);
        utter.rate = 0.98;
        window.speechSynthesis.speak(utter);
      } catch {
        // Ignore if speechSynthesis unavailable
      }
    }
  };

  const handleAction = async (alertId, decision) => {
    setSubmittingId(alertId);
    try {
      await onFeedback(alertId, decision);
    } finally {
      setSubmittingId(null);
    }
  };

  if (!latestAlert) {
    return (
      <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-900/60 px-5 py-4">
        <div className="flex items-center gap-3">
          <CheckCircle2 className="h-5 w-5 text-emerald-400" />
          <div>
            <p className="text-sm font-medium text-slate-200">No Active Distress Alerts</p>
            <p className="text-xs text-slate-400">
              Multimodal gatekeeper is monitoring RAM window & baseline thresholds continuously.
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={onToggleAutoPlay}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-700"
        >
          {autoPlayAudio ? <Volume2 className="h-3.5 w-3.5 text-cyan-400" /> : <VolumeX className="h-3.5 w-3.5 text-slate-400" />}
          Voice Auto-Play: {autoPlayAudio ? "ON" : "OFF"}
        </button>
        <audio ref={audioRef} className="hidden" />
      </div>
    );
  }

  const isPending = latestAlert.feedback === "pending";
  const isHigh = latestAlert.distress_state === "DISTRESS_HIGH";
  const borderClass = isPending
    ? isHigh
      ? "border-rose-500/60 bg-rose-950/35"
      : "border-amber-500/50 bg-amber-950/25"
    : "border-slate-800 bg-slate-900/70";

  const signals = Array.isArray(latestAlert.signals_changed)
    ? latestAlert.signals_changed
    : typeof latestAlert.signals_changed === "string"
      ? (() => {
          try {
            return JSON.parse(latestAlert.signals_changed);
          } catch {
            return [latestAlert.signals_changed];
          }
        })()
      : [];

  return (
    <div className={`rounded-xl border p-5 transition-colors ${borderClass}`}>
      <audio ref={audioRef} className="hidden" />
      <div className="flex flex-col gap-4 lg:flex-row lg:items-start lg:justify-between">
        <div className="space-y-2">
          <div className="flex flex-wrap items-center gap-2">
            <AlertOctagon
              className={`h-5 w-5 ${
                isHigh ? "text-rose-400" : isPending ? "text-amber-400" : "text-slate-400"
              }`}
            />
            <span className="text-sm font-bold tracking-wide text-slate-100">
              {latestAlert.distress_state?.replace("_", " ")} ALERT
            </span>
            <span className="rounded-full bg-slate-800 px-2.5 py-0.5 text-xs text-slate-300">
              Confidence: {Math.round((latestAlert.confidence || 0) * 100)}%
            </span>
            <span
              className={`rounded-full px-2.5 py-0.5 text-xs font-semibold uppercase ${
                latestAlert.feedback === "confirmed"
                  ? "bg-emerald-500/20 text-emerald-300"
                  : latestAlert.feedback === "dismissed"
                    ? "bg-slate-700 text-slate-300"
                    : "bg-amber-500/20 text-amber-300"
              }`}
            >
              {latestAlert.feedback}
            </span>
            <span className="text-xs text-slate-400">
              {new Date(latestAlert.timestamp || latestAlert.triggered_at).toLocaleTimeString()}
            </span>
          </div>

          <p className="text-sm leading-relaxed text-slate-200">
            {latestAlert.explanation || latestAlert.summary_explanation}
          </p>

          {signals.length > 0 && (
            <div className="flex flex-wrap gap-1.5 pt-1">
              {signals.map((sig, idx) => (
                <span
                  key={idx}
                  className="rounded-md border border-slate-700/80 bg-slate-900/80 px-2 py-0.5 text-xs text-cyan-200"
                >
                  {sig}
                </span>
              ))}
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={onToggleAutoPlay}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/90 px-3 py-2 text-xs font-medium text-slate-300 hover:bg-slate-700"
          >
            {autoPlayAudio ? <Volume2 className="h-3.5 w-3.5 text-cyan-400" /> : <VolumeX className="h-3.5 w-3.5" />}
            Auto-Voice
          </button>

          {(latestAlert.audio_base64 || latestAlert.explanation || latestAlert.summary_explanation) && (
            <button
              type="button"
              onClick={() => playAlertAudio(latestAlert)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-2 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25"
            >
              <Play className="h-3.5 w-3.5" />
              {latestAlert.audio_base64 ? "Play Voice Alert (ElevenLabs)" : "Play Voice Alert"}
            </button>
          )}

          {isPending && (
            <>
              <button
                type="button"
                disabled={submittingId === latestAlert.alert_id}
                onClick={() => handleAction(latestAlert.alert_id, "confirmed")}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
              >
                <CheckCircle2 className="h-4 w-4" />
                Confirm Distress
              </button>
              <button
                type="button"
                disabled={submittingId === latestAlert.alert_id}
                onClick={() => handleAction(latestAlert.alert_id, "dismissed")}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-600 bg-slate-800 px-3.5 py-2 text-xs font-semibold text-slate-200 hover:bg-slate-700 disabled:opacity-50"
              >
                <XCircle className="h-4 w-4" />
                Dismiss
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
