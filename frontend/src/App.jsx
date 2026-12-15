import React, { useCallback, useEffect, useState } from "react";
import { io } from "socket.io-client";
import { HeartHandshake } from "lucide-react";

import { DEFAULT_PATIENT_ID, FLASK_SERVER_URL } from "./config.js";
import AlertBanner from "./components/AlertBanner.jsx";
import HistoryTimeline from "./components/HistoryTimeline.jsx";
import LiveCameraPanel from "./components/LiveCameraPanel.jsx";
import LiveVitalsPanel from "./components/LiveVitalsPanel.jsx";
import ReportsAndQA from "./components/ReportsAndQA.jsx";
import SignalQualityBar from "./components/SignalQualityBar.jsx";
import SimulatorBar from "./components/SimulatorBar.jsx";

export default function App() {
  const [patientId] = useState(DEFAULT_PATIENT_ID);
  const [socketConnected, setSocketConnected] = useState(false);
  const [windowSamples, setWindowSamples] = useState([]);
  const [quality, setQuality] = useState({});
  const [cameraMeta, setCameraMeta] = useState({});
  const [baseline, setBaseline] = useState({});
  const [alerts, setAlerts] = useState([]);
  const [statuses, setStatuses] = useState([]);
  const [reports, setReports] = useState([]);
  const [healthInfo, setHealthInfo] = useState({});
  const [autoPlayAudio, setAutoPlayAudio] = useState(true);
  const [syncing, setSyncing] = useState(false);
  const [generatingReport, setGeneratingReport] = useState(false);

  const fetchInitialData = useCallback(async () => {
    try {
      const [healthRes, histRes, repRes] = await Promise.all([
        fetch(`${FLASK_SERVER_URL}/api/health?patient_id=${patientId}`),
        fetch(`${FLASK_SERVER_URL}/api/history?patient_id=${patientId}&hours=24`),
        fetch(`${FLASK_SERVER_URL}/api/reports?patient_id=${patientId}`),
      ]);
      if (healthRes.ok) {
        const h = await healthRes.json();
        setHealthInfo(h);
        if (h.signal_quality) setQuality(h.signal_quality);
        if (h.camera) setCameraMeta(h.camera);
      }
      if (histRes.ok) {
        const hist = await histRes.json();
        setStatuses(hist.statuses || []);
        if (hist.actions?.length) {
          setAlerts((prev) => (prev.length ? prev : hist.actions));
        }
      }
      if (repRes.ok) {
        const rep = await repRes.json();
        setReports(rep.reports || []);
      }
    } catch {
      // Backend might still be starting up; SocketIO reconnect handles live updates
    }
  }, [patientId]);

  useEffect(() => {
    fetchInitialData();
    const socket = io(FLASK_SERVER_URL, {
      transports: ["websocket", "polling"],
      reconnectionDelay: 2000,
    });

    socket.on("connect", () => {
      setSocketConnected(true);
      socket.emit("subscribe_patient", { patient_id: patientId });
    });

    socket.on("disconnect", () => {
      setSocketConnected(false);
    });

    socket.on("initial_state", (payload) => {
      if (!payload) return;
      if (Array.isArray(payload.window)) setWindowSamples(payload.window);
      if (payload.quality) setQuality(payload.quality);
      if (payload.baseline) setBaseline(payload.baseline);
      if (Array.isArray(payload.recent_alerts)) setAlerts(payload.recent_alerts);
    });

    socket.on("live_telemetry", (sample) => {
      if (!sample || (sample.patient_id && sample.patient_id !== patientId)) return;
      if (sample.quality) setQuality(sample.quality);
      if (sample.baseline) setBaseline(sample.baseline);
      setWindowSamples((prev) => [...prev.slice(-119), sample]);
    });

    socket.on("camera_status", (meta) => {
      if (meta) setCameraMeta(meta);
    });

    socket.on("distress_alert", (alert) => {
      if (!alert || (alert.patient_id && alert.patient_id !== patientId)) return;
      setAlerts((prev) => [alert, ...prev.filter((a) => a.alert_id !== alert.alert_id)].slice(0, 25));
    });

    socket.on("alert_feedback_updated", (update) => {
      if (!update) return;
      setAlerts((prev) =>
        prev.map((a) =>
          a.alert_id === update.alert_id
            ? { ...a, feedback: update.feedback, responded_at: update.responded_at }
            : a
        )
      );
    });

    socket.on("pg_sync_update", (summary) => {
      if (!summary || summary.patient_id !== patientId) return;
      setStatuses((prev) => [summary, ...prev].slice(0, 288));
    });

    return () => {
      socket.disconnect();
    };
  }, [patientId, fetchInitialData]);

  const fetchLiveSnapshot = useCallback(async () => {
    try {
      const res = await fetch(`${FLASK_SERVER_URL}/api/telemetry/live?patient_id=${patientId}&limit=120`);
      if (!res.ok) return;
      const data = await res.json();
      if (Array.isArray(data.window)) setWindowSamples(data.window);
      if (data.quality) setQuality(data.quality);
      if (data.camera) setCameraMeta(data.camera);
      if (data.baseline) setBaseline(data.baseline);
      if (Array.isArray(data.recent_alerts) && data.recent_alerts.length) {
        setAlerts(data.recent_alerts);
      }
    } catch {
      // Ignore transient poll failures
    }
  }, [patientId]);

  useEffect(() => {
    fetchLiveSnapshot();
    if (socketConnected) return undefined;
    const timer = setInterval(fetchLiveSnapshot, 2000);
    return () => clearInterval(timer);
  }, [socketConnected, fetchLiveSnapshot]);

  const handleFeedback = async (alertId, decision) => {
    const res = await fetch(`${FLASK_SERVER_URL}/api/alerts/${alertId}/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ feedback: decision, patient_id: patientId }),
    });
    if (res.ok) {
      const updated = await res.json();
      setAlerts((prev) =>
        prev.map((a) =>
          a.alert_id === alertId ? { ...a, feedback: updated.feedback } : a
        )
      );
    }
  };

  const handleManualSync = async () => {
    setSyncing(true);
    try {
      await fetch(`${FLASK_SERVER_URL}/api/sync/now`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ patient_id: patientId }),
      });
      await fetchInitialData();
    } finally {
      setSyncing(false);
    }
  };

  const handleGenerateReport = async () => {
    setGeneratingReport(true);
    try {
      const res = await fetch(`${FLASK_SERVER_URL}/api/reports/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ patient_id: patientId }),
      });
      if (res.ok) {
        const data = await res.json();
        if (data.report) {
          setReports((prev) => [data.report, ...prev]);
        }
      }
    } finally {
      setGeneratingReport(false);
    }
  };

  const handleAskQuestion = async (question) => {
    const res = await fetch(`${FLASK_SERVER_URL}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ patient_id: patientId, question }),
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    return res.json();
  };

  const handleSimulateStep = useCallback(
    async (scenario) => {
      await fetch(`${FLASK_SERVER_URL}/api/simulate/step`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ patient_id: patientId, scenario }),
      });
      await fetchLiveSnapshot();
    },
    [patientId, fetchLiveSnapshot]
  );

  const handleSimulateAudio = useCallback(
    async (kind) => {
      await fetch(`${FLASK_SERVER_URL}/api/audio/simulate_sample`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ patient_id: patientId, kind }),
      });
      await fetchLiveSnapshot();
    },
    [patientId, fetchLiveSnapshot]
  );

  const latestSample = windowSamples[windowSamples.length - 1];

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800/80 bg-slate-900/70 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-cyan-500/15 text-cyan-400 ring-1 ring-cyan-500/30">
              <HeartHandshake className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-slate-100">
                HealzU Bedside Monitor <span className="text-xs font-normal text-cyan-400">v5</span>
              </h1>
              <p className="text-xs text-slate-400">
                Adaptive Multimodal Distress Detection • Patient:{" "}
                <strong className="text-slate-200">{patientId}</strong>
              </p>
            </div>
          </div>

          <div className="text-right text-[11px] text-slate-400">
            <div>Flask Server: {FLASK_SERVER_URL}</div>
            <div>Adaption: {healthInfo?.adaption_mode || "checking..."}</div>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-5 px-4 py-5 sm:px-6">
        <SignalQualityBar
          socketConnected={socketConnected}
          quality={quality}
          cameraMeta={cameraMeta}
          healthInfo={healthInfo}
          distressState={latestSample?.distress_state}
        />

        <SimulatorBar onSimulateStep={handleSimulateStep} onSimulateAudio={handleSimulateAudio} />

        <AlertBanner
          alerts={alerts}
          onFeedback={handleFeedback}
          autoPlayAudio={autoPlayAudio}
          onToggleAutoPlay={() => setAutoPlayAudio((v) => !v)}
        />

        <LiveCameraPanel cameraMeta={cameraMeta} quality={quality} latestSample={latestSample} />

        <LiveVitalsPanel windowSamples={windowSamples} baseline={baseline} healthInfo={healthInfo} />

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <HistoryTimeline
            statuses={statuses}
            onManualSync={handleManualSync}
            syncing={syncing}
          />
          <ReportsAndQA
            reports={reports}
            onGenerateReport={handleGenerateReport}
            generatingReport={generatingReport}
            onAskQuestion={handleAskQuestion}
          />
        </div>
      </main>
    </div>
  );
}
