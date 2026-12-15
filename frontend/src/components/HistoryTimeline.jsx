import React from "react";
import { Clock, RefreshCw } from "lucide-react";

const STATUS_BADGE = {
  NORMAL: "border-emerald-500/30 bg-emerald-500/15 text-emerald-300",
  MILD_DISCOMFORT: "border-amber-500/30 bg-amber-500/15 text-amber-300",
  DISTRESS_HIGH: "border-rose-500/40 bg-rose-500/20 text-rose-300",
  MISSING_DATA: "border-slate-700 bg-slate-800 text-slate-400",
};

export default function HistoryTimeline({ statuses, onManualSync, syncing }) {
  return (
    <div className="flex flex-col rounded-xl border border-slate-800 bg-slate-900/85 p-4">
      <div className="mb-3 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Clock className="h-4 w-4 text-indigo-400" />
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              5-Minute Classified History (CSV Archive)
            </h3>
            <p className="text-[11px] text-slate-400">
              Aggregated from real-time .csv logs every 5 minutes (zero DB latency)
            </p>
          </div>
        </div>
        <button
          type="button"
          disabled={syncing}
          onClick={onManualSync}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${syncing ? "animate-spin" : ""}`} />
          Sync 5-Min Now
        </button>
      </div>

      {!statuses || statuses.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-800 p-6 text-center text-xs text-slate-400">
          No 5-minute classified CSV summaries recorded yet. Click{" "}
          <span className="text-slate-200">Sync 5-Min Now</span> after sending telemetry, or wait for the
          scheduled 5-minute summary job.
        </div>
      ) : (
        <div className="max-h-80 space-y-2.5 overflow-y-auto pr-1">
          {statuses.map((row, idx) => (
            <div
              key={row.id || `${row.window_end}-${idx}`}
              className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span
                    className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
                      STATUS_BADGE[row.classified_status] || STATUS_BADGE.MISSING_DATA
                    }`}
                  >
                    {row.classified_status}
                  </span>
                  <span className="font-medium text-slate-300">
                    {row.window_end ? new Date(row.window_end).toLocaleTimeString() : "Window"}
                  </span>
                  <span className="text-slate-500">({row.sample_count} CSV rows)</span>
                </div>
                <span className="text-[11px] text-slate-400">
                  Expr: <strong className="text-slate-200">{row.dominant_expression}</strong> •{" "}
                  {row.signal_availability}
                </span>
              </div>

              <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-slate-400">
                <span>Mean BPM: {row.mean_bpm ?? "—"}</span>
                <span>Min SpO2: {row.min_spo2 !== null && row.min_spo2 !== undefined ? `${row.min_spo2}%` : "—"}</span>
                <span>Agitation: {row.agitation_duration_sec ?? 0}s</span>
                <span>Alerts: {row.alert_count ?? 0}</span>
              </div>

              {row.baseline_deviation_summary && (
                <p className="mt-1.5 text-[11px] text-slate-400">{row.baseline_deviation_summary}</p>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
