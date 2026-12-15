import React, { useState } from "react";
import { FileText, MessageSquare, Send, Sparkles } from "lucide-react";

export default function ReportsAndQA({
  reports,
  onGenerateReport,
  generatingReport,
  onAskQuestion,
}) {
  const [activeTab, setActiveTab] = useState("qa");
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      text: "Ask me about this patient's 5-minute classified history, baseline shifts, or caregiver alert confirmations.",
    },
  ]);
  const [asking, setAsking] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || asking) return;

    setMessages((prev) => [...prev, { role: "user", text: trimmed }]);
    setQuestion("");
    setAsking(true);
    try {
      const resp = await onAskQuestion(trimmed);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: resp.answer || "No response returned.",
          meta: `Grounded in ${resp.grounded_windows ?? 0} 5-minute CSV archive windows`,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", text: `Error querying Gemini Q&A: ${err.message}` },
      ]);
    } finally {
      setAsking(false);
    }
  };

  return (
    <div className="flex flex-col rounded-xl border border-slate-800 bg-slate-900/85 p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1 rounded-lg bg-slate-950 p-1">
          <button
            type="button"
            onClick={() => setActiveTab("qa")}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
              activeTab === "qa"
                ? "bg-slate-800 text-cyan-300"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <MessageSquare className="h-3.5 w-3.5" />
            Gemini History Q&A
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("reports")}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
              activeTab === "reports"
                ? "bg-slate-800 text-cyan-300"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <FileText className="h-3.5 w-3.5" />
            Periodic Reports ({reports?.length || 0})
          </button>
        </div>

        {activeTab === "reports" && (
          <button
            type="button"
            disabled={generatingReport}
            onClick={onGenerateReport}
            className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5" />
            {generatingReport ? "Generating..." : "Generate Report Now"}
          </button>
        )}
      </div>

      {activeTab === "qa" ? (
        <div className="flex h-80 flex-col justify-between">
          <div className="space-y-2.5 overflow-y-auto pr-1">
            {messages.map((m, idx) => (
              <div
                key={idx}
                className={`rounded-lg p-3 text-xs leading-relaxed ${
                  m.role === "user"
                    ? "ml-8 border border-cyan-500/30 bg-cyan-950/30 text-cyan-100"
                    : "mr-6 border border-slate-800 bg-slate-950/80 text-slate-200"
                }`}
              >
                <p className="whitespace-pre-wrap">{m.text}</p>
                {m.meta && <p className="mt-1 text-[10px] text-slate-500">{m.meta}</p>}
              </div>
            ))}
          </div>

          <form onSubmit={handleSubmit} className="mt-3 flex gap-2">
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="e.g., How many discomfort windows occurred in the last 4 hours?"
              className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-500 focus:outline-none"
            />
            <button
              type="submit"
              disabled={asking || !question.trim()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-cyan-500 disabled:opacity-50"
            >
              <Send className="h-3.5 w-3.5" />
              Ask
            </button>
          </form>
        </div>
      ) : (
        <div className="max-h-80 space-y-3 overflow-y-auto pr-1">
          {!reports || reports.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-800 p-6 text-center text-xs text-slate-400">
              No periodic longitudinal reports generated yet. Reports run every 4 hours or on demand.
            </div>
          ) : (
            reports.map((rep) => (
              <div
                key={rep.id}
                className="rounded-lg border border-slate-800 bg-slate-950/75 p-3.5 text-xs"
              >
                <div className="mb-2 flex items-center justify-between text-[11px] text-slate-400">
                  <span>
                    Report #{rep.id} • Trend:{" "}
                    <strong className="uppercase text-cyan-300">{rep.trend_direction}</strong>
                  </span>
                  <span>{rep.created_at ? new Date(rep.created_at).toLocaleString() : ""}</span>
                </div>
                <pre className="whitespace-pre-wrap font-sans text-xs leading-relaxed text-slate-200">
                  {rep.report_markdown}
                </pre>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
}
