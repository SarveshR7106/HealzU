import React from "react";
import { Activity, Cpu, Eye, HeartPulse, Mic, Move, ShieldAlert, Volume2, Wind } from "lucide-react";

function Sparkline({ data, color = "#22d3ee", min, max }) {
  const numeric = data.filter((v) => typeof v === "number" && !Number.isNaN(v));
  if (numeric.length < 2) {
    return (
      <div className="flex h-12 items-center justify-center text-[11px] text-slate-600">
        Collecting 30s window...
      </div>
    );
  }

  const lo = min !== undefined ? min : Math.min(...numeric);
  const hi = max !== undefined ? max : Math.max(...numeric);
  const span = Math.max(hi - lo, 0.001);
  const width = 220;
  const height = 44;

  const points = numeric
    .map((val, idx) => {
      const x = (idx / (numeric.length - 1)) * width;
      const y = height - ((val - lo) / span) * (height - 6) - 3;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="h-12 w-full overflow-visible">
      <polyline
        fill="none"
        stroke={color}
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        points={points}
      />
    </svg>
  );
}

function MetricCard({
  title,
  subtitle,
  value,
  unit,
  baselineText,
  series,
  color,
  icon: Icon,
  min,
  max,
}) {
  const hasValue = value !== null && value !== undefined && value !== "";
  return (
    <div className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-900/85 p-4">
      <div className="flex items-start justify-between gap-2">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">{title}</p>
          <p className="text-[11px] text-slate-500">{subtitle}</p>
        </div>
        <div className="rounded-lg bg-slate-800/80 p-2 text-slate-300">
          <Icon className="h-4 w-4" style={{ color }} />
        </div>
      </div>

      <div className="my-3 flex items-baseline gap-1.5">
        {hasValue ? (
          <>
            <span className="text-2xl font-bold tabular-nums text-slate-100">{value}</span>
            <span className="text-xs text-slate-400">{unit}</span>
          </>
        ) : (
          <span className="text-sm font-medium text-amber-400/90">Signal Offline</span>
        )}
      </div>

      <Sparkline data={series} color={color} min={min} max={max} />

      <div className="mt-2 flex items-center justify-between border-t border-slate-800/80 pt-2 text-[11px] text-slate-400">
        <span>{baselineText}</span>
        <span>30s RAM window</span>
      </div>
    </div>
  );
}

export default function LiveVitalsPanel({ windowSamples, baseline, healthInfo }) {
  const latest = windowSamples?.[windowSamples.length - 1] || {};
  const toNumSeries = (key) =>
    (windowSamples || []).map((s) => {
      const n = Number(s[key]);
      return s[key] === "" || s[key] === null || s[key] === undefined || Number.isNaN(n)
        ? null
        : n;
    });

  const baseBpm = baseline?.baseline_bpm ?? 74;
  const baseSpo2 = baseline?.baseline_spo2 ?? 97.5;
  const baseJerk = baseline?.baseline_jerk ?? 0.15;
  const baseAudio = baseline?.baseline_audio_rms ?? 0.04;

  const audioClass = latest.audio_event_class || "awaiting";
  const audioLabel = latest.audio_event_label || latest.vocalization_tag || "—";
  const audioDistressActive =
    audioClass === "distress_vocalization" || audioClass === "breathing_labored";

  const anomalyDetected = Boolean(latest.sensor_anomaly_detected);
  const anomalyFlags = Array.isArray(latest.anomaly_flags_list)
    ? latest.anomaly_flags_list
    : latest.anomaly_flags
      ? String(latest.anomaly_flags).split("|").filter(Boolean)
      : [];

  return (
    <section className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
          Live Multimodal Telemetry (Wearable ESP32 + ESP32-CAM)
        </h2>
        <div className="flex flex-wrap items-center gap-3 text-xs text-slate-400">
          <span>
            Posture: <strong className="text-emerald-300">{latest.posture_label || "UNKNOWN"}</strong>
          </span>
          <span>
            Emotion: <strong className="text-cyan-300">{latest.emotion_label || latest.dominant_expression || "unknown"}</strong>
          </span>
          {latest.vocalization_tag && (
            <span>
              Audio Tag: <strong className="text-amber-300">{latest.vocalization_tag}</strong>
            </span>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
        <MetricCard
          title="Heart Rate (MAX30102)"
          subtitle="Wearable pulse oximetry"
          value={latest.bpm}
          unit="BPM"
          baselineText={`Baseline: ${baseBpm} BPM`}
          series={toNumSeries("bpm")}
          color="#fb7185"
          icon={HeartPulse}
        />

        <MetricCard
          title="SpO2 (MAX30102)"
          subtitle="Peripheral oxygen saturation"
          value={latest.spo2}
          unit="%"
          baselineText={`Baseline: ${baseSpo2}%`}
          series={toNumSeries("spo2")}
          color="#38bdf8"
          icon={Wind}
          min={85}
          max={100}
        />

        <MetricCard
          title="Accel Jerk (MPU6050)"
          subtitle="3-axis movement derivative"
          value={latest.accel_jerk}
          unit="m/s³"
          baselineText={`Baseline: ${baseJerk} m/s³`}
          series={toNumSeries("accel_jerk")}
          color="#f59e0b"
          icon={Move}
          min={0}
        />

        <MetricCard
          title="Audio Envelope (MAX9814)"
          subtitle="Vocalization RMS + YAMNet/Scribe"
          value={latest.audio_rms}
          unit="RMS"
          baselineText={`Baseline: ${baseAudio} RMS`}
          series={toNumSeries("audio_rms")}
          color="#a78bfa"
          icon={Mic}
          min={0}
        />

        <MetricCard
          title="Pose Agitation (MediaPipe)"
          subtitle="Posture & upper-body velocity"
          value={latest.pose_agitation_score}
          unit="/ 1.0"
          baselineText="Mild ≥ 0.45 | High ≥ 0.72"
          series={toNumSeries("pose_agitation_score")}
          color="#34d399"
          icon={Activity}
          min={0}
          max={1}
        />

        <MetricCard
          title="Face Distress (Blendshapes + Geometry)"
          subtitle="Grimace, fatigue & pain score"
          value={latest.face_distress_score}
          unit="/ 1.0"
          baselineText="Mild ≥ 0.42 | High ≥ 0.68"
          series={toNumSeries("face_distress_score")}
          color="#f472b6"
          icon={Eye}
          min={0}
          max={1}
        />
      </div>

      {/* Integrated Audio ML & Health Monitor Anomaly ML Cards */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/85 p-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <div className="rounded-lg bg-violet-500/15 p-2 text-violet-300">
                <Volume2 className="h-4 w-4" />
              </div>
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                  Audio Distress Classifier (HealzU_Audio_ML)
                </h3>
                <p className="text-[11px] text-slate-400">
                  Engine: {latest.audio_source || healthInfo?.models_status?.audio_backend || "yamnet/dsp"}
                </p>
              </div>
            </div>
            <span
              className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
                audioDistressActive
                  ? "border-rose-500/40 bg-rose-500/15 text-rose-300"
                  : "border-slate-700 bg-slate-800 text-slate-300"
              }`}
            >
              {audioClass}
            </span>
          </div>

          <div className="mt-3 grid grid-cols-3 gap-2 text-xs">
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
              <div className="text-[10px] uppercase text-slate-400">Event Label</div>
              <div className="mt-0.5 font-semibold text-slate-100">{audioLabel}</div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
              <div className="text-[10px] uppercase text-slate-400">Confidence</div>
              <div className="mt-0.5 font-semibold text-slate-100">
                {latest.audio_confidence !== null && latest.audio_confidence !== undefined
                  ? `${Math.round(Number(latest.audio_confidence) * 100)}%`
                  : "—"}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
              <div className="text-[10px] uppercase text-slate-400">Level (dBFS)</div>
              <div className="mt-0.5 font-semibold text-slate-100">
                {latest.audio_rms_db !== null && latest.audio_rms_db !== undefined
                  ? `${latest.audio_rms_db} dB`
                  : "—"}
              </div>
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/85 p-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <div
                className={`rounded-lg p-2 ${
                  anomalyDetected
                    ? "bg-rose-500/20 text-rose-300"
                    : "bg-emerald-500/15 text-emerald-300"
                }`}
              >
                {anomalyDetected ? <ShieldAlert className="h-4 w-4" /> : <Cpu className="h-4 w-4" />}
              </div>
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                  Sensor Anomaly Detection (Health Monitor ML)
                </h3>
                <p className="text-[11px] text-slate-400">
                  Random Forest + Decision Tree + Rule Screening
                </p>
              </div>
            </div>
            <span
              className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
                anomalyDetected
                  ? "border-rose-500/40 bg-rose-500/15 text-rose-300"
                  : "border-emerald-500/30 bg-emerald-500/15 text-emerald-300"
              }`}
            >
              {anomalyDetected
                ? `ANOMALY (${latest.sensor_anomaly_score ?? 0})`
                : `NORMAL (${latest.sensor_anomaly_score ?? 0})`}
            </span>
          </div>

          <div className="mt-3 grid grid-cols-3 gap-2 text-xs">
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
              <div className="text-[10px] uppercase text-slate-400">Physiological</div>
              <div className="mt-0.5 truncate font-semibold text-slate-100" title={latest.physiological_state}>
                {latest.physiological_state || "—"}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
              <div className="text-[10px] uppercase text-slate-400">Movement ML</div>
              <div className="mt-0.5 truncate font-semibold text-slate-100" title={latest.movement_state}>
                {latest.movement_state || "—"}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
              <div className="text-[10px] uppercase text-slate-400">Audio ML</div>
              <div className="mt-0.5 truncate font-semibold text-slate-100" title={latest.audio_state}>
                {latest.audio_state || "—"}
              </div>
            </div>
          </div>

          {anomalyFlags.length > 0 && anomalyFlags[0] !== "normal" && (
            <div className="mt-2 flex flex-wrap gap-1.5">
              {anomalyFlags.map((flag) => (
                <span
                  key={flag}
                  className="rounded border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 text-[10px] font-medium text-amber-200"
                >
                  {flag}
                </span>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
