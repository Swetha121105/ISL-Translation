
import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  BookOpen,
  Camera,
  CameraOff,
  Check,
  CheckCircle2,
  Clipboard,
  Clock3,
  Code2,
  Copy,
  Database,
  Download,
  FileText,
  Home,
  Languages,
  LayoutDashboard,
  LoaderCircle,
  Menu,
  Moon,
  Play,
  RotateCcw,
  Search,
  ShieldCheck,
  Sparkles,
  Sun,
  Trash2,
  Video,
  Wifi,
  WifiOff,
  X,
  Zap,
  ChevronRight,
} from "lucide-react";

const API = "http://127.0.0.1:5000";
const HISTORY_KEY = "isl-translator-history-v1";
const THEME_KEY = "isl-theme";

const NAVIGATION = [
  { id: "home", label: "Home", icon: Home },
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "translate", label: "Live Translation", icon: Languages },
  { id: "history", label: "History", icon: Clock3 },
  { id: "about", label: "About Project", icon: BookOpen },
];

function readHistory() {
  try {
    const value = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    return Array.isArray(value) ? value : [];
  } catch {
    return [];
  }
}

function readTheme() {
  try {
    return localStorage.getItem(THEME_KEY) === "dark";
  } catch {
    return false;
  }
}

function PageTitle({ eyebrow, title, description, action }) {
  return (
    <div className="mb-7 flex flex-wrap items-end justify-between gap-4">
      <div>
        <p className="mb-2 text-xs font-bold uppercase tracking-[0.17em] text-indigo-600">
          {eyebrow}
        </p>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
          {title}
        </h1>
        <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-500">
          {description}
        </p>
      </div>
      {action}
    </div>
  );
}

function StatCard({ icon: Icon, label, value, note, tint = "indigo" }) {
  const tones = {
    indigo: "bg-indigo-50 text-indigo-600",
    emerald: "bg-emerald-50 text-emerald-600",
    amber: "bg-amber-50 text-amber-600",
    violet: "bg-violet-50 text-violet-600",
  };

  return (
    <div className="surface p-5">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-sm font-medium text-slate-500">{label}</p>
          <p className="mt-3 text-3xl font-bold tracking-tight text-slate-900">
            {value}
          </p>
        </div>
        <div className={`rounded-xl p-3 ${tones[tint] || tones.indigo}`}>
          <Icon size={21} />
        </div>
      </div>
      <p className="mt-3 text-xs leading-5 text-slate-500">{note}</p>
    </div>
  );
}

function EmptyState({ icon: Icon, title, description, action }) {
  return (
    <div className="flex min-h-56 flex-col items-center justify-center px-5 py-10 text-center">
      <div className="rounded-2xl bg-indigo-50 p-4 text-indigo-600">
        <Icon size={29} />
      </div>
      <h3 className="mt-4 font-bold text-slate-900">{title}</h3>
      <p className="mt-2 max-w-sm text-sm leading-6 text-slate-500">
        {description}
      </p>
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}

function HistoryTable({ entries }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[600px] text-left text-sm">
        <thead className="bg-slate-50 text-xs uppercase tracking-wide text-slate-500">
          <tr>
            <th className="px-5 py-4 font-semibold">Predicted word</th>
            <th className="px-5 py-4 font-semibold">Date & time</th>
            <th className="px-5 py-4 font-semibold">Confidence</th>
            <th className="px-5 py-4 font-semibold">Level</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100">
          {entries.map((item) => (
            <tr key={item.id} className="hover:bg-slate-50">
              <td className="px-5 py-4">
                <div className="flex items-center gap-3">
                  <div className="rounded-lg bg-indigo-50 p-2 text-indigo-600">
                    <Languages size={17} />
                  </div>
                  <span className="font-semibold text-slate-800">
                    {item.word}
                  </span>
                </div>
              </td>
              <td className="px-5 py-4 text-slate-500">
                {new Date(item.createdAt).toLocaleString()}
              </td>
              <td className="px-5 py-4 font-semibold text-slate-700">
                {Number(item.confidence).toFixed(2)}%
              </td>
              <td className="px-5 py-4">
                <span
                  className={`rounded-full px-2.5 py-1 text-xs font-semibold ${
                    item.confidence >= 80
                      ? "bg-emerald-50 text-emerald-700"
                      : item.confidence >= 60
                      ? "bg-amber-50 text-amber-700"
                      : "bg-rose-50 text-rose-700"
                  }`}
                >
                  {item.confidence >= 80
                    ? "High"
                    : item.confidence >= 60
                    ? "Moderate"
                    : "Low"}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function App() {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const cancelRef = useRef(false);
  const mountedRef = useRef(true);
  const countdownTimerRef = useRef(null);

  const [page, setPage] = useState("home");
  const [mobileMenu, setMobileMenu] = useState(false);
  const [backendReady, setBackendReady] = useState(false);
  const [cameraReady, setCameraReady] = useState(false);
  const [countdown, setCountdown] = useState(0);
  const [recording, setRecording] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState(readHistory);
  const [searchTerm, setSearchTerm] = useState("");
  const [filter, setFilter] = useState("all");
  const [darkMode, setDarkMode] = useState(readTheme);
  const [copied, setCopied] = useState(false);

  const refreshBackend = useCallback(async () => {
    try {
      const response = await fetch(`${API}/api/health`);
      if (!response.ok) throw new Error("Backend is unavailable");
      if (mountedRef.current) setBackendReady(true);
    } catch {
      if (mountedRef.current) setBackendReady(false);
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    refreshBackend();

    const onStorage = (event) => {
      if (event.key === HISTORY_KEY) setHistory(readHistory());
    };

    window.addEventListener("storage", onStorage);

    return () => {
      mountedRef.current = false;
      window.removeEventListener("storage", onStorage);
      clearInterval(countdownTimerRef.current);
      streamRef.current?.getTracks().forEach((track) => track.stop());

      const recorder = recorderRef.current;
      if (recorder && recorder.state !== "inactive") {
        recorder.ondataavailable = null;
        recorder.onstop = null;
        recorder.stop();
      }
    };
  }, [refreshBackend]);

  useEffect(() => {
    document.documentElement.dataset.theme = darkMode ? "dark" : "light";
    try {
      localStorage.setItem(THEME_KEY, darkMode ? "dark" : "light");
    } catch {
      // Theme still works when local storage is unavailable.
    }
  }, [darkMode]);

  function navigate(nextPage) {
    setPage(nextPage);
    setMobileMenu(false);
    setError("");
  }

  function saveHistoryEntry(entry) {
    setHistory((previous) => {
      const updated = [entry, ...previous].slice(0, 500);
      try {
        localStorage.setItem(HISTORY_KEY, JSON.stringify(updated));
      } catch {
        setError("Prediction succeeded, but browser storage is full.");
      }
      return updated;
    });
  }

  async function startCamera() {
    setError("");

    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Camera access requires localhost or a secure browser connection.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: "user",
        },
        audio: false,
      });

      if (!mountedRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }

      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      setCameraReady(true);
      setResult(null);
    } catch (err) {
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      setCameraReady(false);
      setError(
        err.name === "NotAllowedError"
          ? "Camera permission was denied. Allow camera access in your browser settings."
          : err.message || "Unable to start the camera."
      );
    }
  }

  function stopCamera() {
    cancelRef.current = true;
    clearInterval(countdownTimerRef.current);

    const recorder = recorderRef.current;
    if (recorder && recorder.state !== "inactive") {
      recorder.stop();
    }

    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    recorderRef.current = null;
    chunksRef.current = [];

    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
    }

    setCameraReady(false);
    setCountdown(0);
    setRecording(false);
    setLoading(false);
    setResult(null);
    setError("");
  }

  async function recordAndPredict() {
    if (
      !streamRef.current ||
      !cameraReady ||
      recording ||
      loading ||
      countdown > 0
    ) {
      return;
    }

    setError("");
    setResult(null);
    cancelRef.current = false;
    chunksRef.current = [];
    setCountdown(3);

    try {
      // Visible 3–2–1 countdown before recording.
      for (let seconds = 3; seconds > 0; seconds--) {
        if (cancelRef.current) return;
        setCountdown(seconds);
        await new Promise((resolve) => {
          countdownTimerRef.current = setTimeout(resolve, 1000);
        });
      }

      setCountdown(0);
      if (cancelRef.current) return;

      const mimeType = [
        "video/webm;codecs=vp8",
        "video/webm",
      ].find((type) => MediaRecorder.isTypeSupported(type));

      if (!mimeType) {
        throw new Error("This browser does not support the required video format.");
      }

      const recorder = new MediaRecorder(streamRef.current, { mimeType });
      recorderRef.current = recorder;

      recorder.ondataavailable = (event) => {
        if (event.data?.size) chunksRef.current.push(event.data);
      };

      const stopped = new Promise((resolve, reject) => {
        recorder.onstop = resolve;
        recorder.onerror = () => reject(new Error("Video recording failed."));
      });

      setRecording(true);
      recorder.start(200);

      await new Promise((resolve) => setTimeout(resolve, 2000));

      if (cancelRef.current) {
        if (recorder.state !== "inactive") recorder.stop();
        await stopped.catch(() => {});
        return;
      }

      if (recorder.state !== "inactive") recorder.stop();
      await stopped;

      if (cancelRef.current) return;

      setRecording(false);
      setLoading(true);

      const blob = new Blob(chunksRef.current, { type: mimeType });
      if (!blob.size) throw new Error("The recorded video is empty.");

      const formData = new FormData();
      formData.append("video", blob, "isl-sign.webm");

      const response = await fetch(`${API}/api/predict`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Prediction failed.");
      }
      if (cancelRef.current) return;

      setResult(data);

      saveHistoryEntry({
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        word: data.predicted_word || data.displayed_word || "Unknown",
        displayedWord: data.displayed_word || data.predicted_word || "Unknown",
        confidence: Number(data.confidence) || 0,
        topPredictions: Array.isArray(data.top_predictions)
          ? data.top_predictions
          : [],
        createdAt: new Date().toISOString(),
      });
    } catch (err) {
      if (!cancelRef.current) {
        setError(err.message || "Unable to predict the sign.");
      }
    } finally {
      recorderRef.current = null;
      chunksRef.current = [];
      setCountdown(0);
      setRecording(false);
      setLoading(false);
    }
  }

  async function copyPrediction() {
    if (!result) return;

    const text = [
      `Predicted word: ${result.predicted_word || result.displayed_word}`,
      `Displayed result: ${result.displayed_word || result.predicted_word}`,
      `Confidence: ${Number(result.confidence).toFixed(2)}%`,
    ].join("\n");

    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setError("Copy failed. Please use localhost in a supported browser and try again.");
    }
  }

  function exportHistoryCSV() {
    if (!history.length) {
      setError("There are no saved predictions to export.");
      return;
    }

    const escapeCSV = (value) =>
      `"${String(value ?? "").replace(/"/g, '""')}"`;

    const columns = [
      "Predicted Word",
      "Displayed Result",
      "Confidence (%)",
      "Date and Time",
    ];

    const rows = history.map((item) => [
      item.word,
      item.displayedWord || item.word,
      Number(item.confidence).toFixed(2),
      new Date(item.createdAt).toLocaleString(),
    ]);

    const csv = [
      columns.map(escapeCSV).join(","),
      ...rows.map((row) => row.map(escapeCSV).join(",")),
    ].join("\r\n");

    const blob = new Blob(["\uFEFF", csv], {
      type: "text/csv;charset=utf-8;",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `isl-history-${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function clearHistory() {
    if (!window.confirm("Delete all saved prediction history from this browser?")) {
      return;
    }

    setHistory([]);
    try {
      localStorage.removeItem(HISTORY_KEY);
    } catch {
      setError("Could not clear browser storage.");
    }
  }

  function resetPrediction() {
    setResult(null);
    setError("");
    setCopied(false);
  }

  const averageConfidence = history.length
    ? history.reduce((sum, item) => sum + Number(item.confidence || 0), 0) /
      history.length
    : 0;

  const uniqueWords = new Set(history.map((item) => item.word)).size;
  const recentActivity = history.slice(0, 6);

  const lastSevenDays = Array.from({ length: 7 }, (_, index) => {
    const date = new Date();
    date.setHours(0, 0, 0, 0);
    date.setDate(date.getDate() - (6 - index));

    return {
      date,
      count: history.filter(
        (item) =>
          new Date(item.createdAt).toDateString() === date.toDateString()
      ).length,
    };
  });

  const maxDailyCount = Math.max(
    1,
    ...lastSevenDays.map((day) => day.count)
  );

  const mostFrequentWords = Object.entries(
    history.reduce((counts, item) => {
      const word = item.word || "Unknown";
      counts[word] = (counts[word] || 0) + 1;
      return counts;
    }, {})
  )
    .map(([word, count]) => ({ word, count }))
    .sort((a, b) => b.count - a.count)
    .slice(0, 5);

  const confidenceGroups = [
    {
      label: "High (80–100%)",
      count: history.filter((item) => item.confidence >= 80).length,
      color: "bg-emerald-500",
    },
    {
      label: "Moderate (60–79.9%)",
      count: history.filter(
        (item) => item.confidence >= 60 && item.confidence < 80
      ).length,
      color: "bg-amber-500",
    },
    {
      label: "Low (below 60%)",
      count: history.filter((item) => item.confidence < 60).length,
      color: "bg-rose-500",
    },
  ];

  const maxWordCount = Math.max(
    1,
    ...mostFrequentWords.map((item) => item.count)
  );

  const filteredHistory = history.filter((item) => {
    const matchesSearch = `${item.word} ${item.displayedWord || ""}`
      .toLowerCase()
      .includes(searchTerm.toLowerCase());

    const matchesFilter =
      filter === "all" ||
      (filter === "high" && item.confidence >= 80) ||
      (filter === "low" && item.confidence < 60);

    return matchesSearch && matchesFilter;
  });

  function renderHome() {
    return (
      <div className="page-enter space-y-7">
        <section className="relative overflow-hidden rounded-3xl bg-gradient-to-br from-indigo-700 via-indigo-600 to-violet-700 p-7 text-white sm:p-10">
          <div className="pointer-events-none absolute -right-12 -top-16 h-64 w-64 rounded-full border-[38px] border-white/10" />
          <div className="relative max-w-2xl">
            <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-white/20 bg-white/10 px-3 py-2 text-xs font-semibold">
              <Sparkles size={15} /> AI-POWERED SIGN RECOGNITION
            </div>
            <h1 className="text-3xl font-bold leading-tight sm:text-5xl">
              Every sign has
              <br />
              something to say.
            </h1>
            <p className="mt-5 max-w-xl text-sm leading-7 text-indigo-100 sm:text-base">
              Recognize selected Indian Sign Language words using landmark
              extraction and a trained CNN–Transformer model.
            </p>
            <div className="mt-7 flex flex-wrap gap-3">
              <button
                className="primary-button bg-white text-indigo-700 hover:bg-indigo-50"
                onClick={() => navigate("translate")}
              >
                <Camera size={18} /> Start translating
              </button>
              <button
                className="secondary-button border-white/30 bg-white/10 text-white hover:bg-white/20"
                onClick={() => navigate("about")}
              >
                Explore the project
              </button>
            </div>
            <div className="mt-8 flex flex-wrap gap-5 text-sm text-indigo-100">
              <span className="flex items-center gap-2">
                <CheckCircle2 size={16} /> 49 trained classes
              </span>
              <span className="flex items-center gap-2">
                <CheckCircle2 size={16} /> Hand and pose landmarks
              </span>
              <span className="flex items-center gap-2">
                <CheckCircle2 size={16} /> Video-based prediction
              </span>
            </div>
          </div>
        </section>

        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <StatCard icon={Activity} label="Total predictions" value={history.length} note="Saved in this browser" />
          <StatCard icon={Languages} label="Unique words" value={uniqueWords} note="Distinct predicted labels" tint="violet" />
          <StatCard icon={Zap} label="Average confidence" value={`${averageConfidence.toFixed(1)}%`} note="Average saved model confidence" tint="emerald" />
          <StatCard icon={Wifi} label="Backend status" value={backendReady ? "Online" : "Offline"} note={backendReady ? "Flask API is responding" : "Start the Flask server"} tint={backendReady ? "emerald" : "amber"} />
        </div>

        <div className="grid gap-6 lg:grid-cols-2">
          <section className="surface p-6">
            <h2 className="font-bold">How to use the translator</h2>
            <p className="mt-1 text-sm text-slate-500">Three simple steps</p>
            <div className="mt-6 space-y-5">
              {[
                ["01", "Start your camera", "Allow camera access and position your hands in view."],
                ["02", "Perform an ISL sign", "Use the three-second countdown to prepare for recording."],
                ["03", "View the prediction", "Check the predicted word, confidence, and top alternatives."],
              ].map(([number, title, detail]) => (
                <div className="flex gap-4" key={number}>
                  <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-indigo-50 font-bold text-indigo-700">{number}</div>
                  <div>
                    <h3 className="font-semibold">{title}</h3>
                    <p className="mt-1 text-sm leading-6 text-slate-500">{detail}</p>
                  </div>
                </div>
              ))}
            </div>
            <button className="primary-button mt-6" onClick={() => navigate("translate")}>
              Open live translation <ChevronRight size={17} />
            </button>
          </section>

          <section className="surface p-6">
            <div className="flex items-center justify-between">
              <h2 className="font-bold">Recent predictions</h2>
              <button className="text-sm font-semibold text-indigo-600" onClick={() => navigate("history")}>View history</button>
            </div>
            {recentActivity.length ? (
              <div className="mt-4 divide-y divide-slate-100">
                {recentActivity.slice(0, 5).map((item) => (
                  <div key={item.id} className="flex items-center gap-3 py-3">
                    <div className="rounded-xl bg-indigo-50 p-2.5 text-indigo-600"><Languages size={18} /></div>
                    <div className="min-w-0 flex-1">
                      <p className="truncate font-semibold">{item.word}</p>
                      <p className="text-xs text-slate-500">{new Date(item.createdAt).toLocaleString()}</p>
                    </div>
                    <span className="text-sm font-semibold text-emerald-700">{Number(item.confidence).toFixed(1)}%</span>
                  </div>
                ))}
              </div>
            ) : (
              <EmptyState icon={Clock3} title="No predictions yet" description="Your recent predictions will appear here." action={<button className="secondary-button" onClick={() => navigate("translate")}>Try a sign</button>} />
            )}
          </section>
        </div>
      </div>
    );
  }

  function renderDashboard() {
    return (
      <div className="page-enter">
        <PageTitle
          eyebrow="Overview"
          title="Your dashboard"
          description="Explore activity, frequently predicted words, and confidence levels calculated from saved predictions."
          action={<button className="primary-button" onClick={() => navigate("translate")}><Camera size={17} /> New prediction</button>}
        />

        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <StatCard icon={Activity} label="Total predictions" value={history.length} note="All saved results" />
          <StatCard icon={Languages} label="Unique words" value={uniqueWords} note="Distinct predicted labels" tint="violet" />
          <StatCard icon={Zap} label="Average confidence" value={`${averageConfidence.toFixed(1)}%`} note="Mean saved confidence" tint="emerald" />
          <StatCard icon={ShieldCheck} label="High confidence" value={history.filter((item) => item.confidence >= 80).length} note="Confidence at least 80%" tint="amber" />
        </div>

        <div className="mt-6 grid gap-6 xl:grid-cols-5">
          <section className="surface p-6 xl:col-span-3">
            <h2 className="font-bold">Prediction activity</h2>
            <p className="mt-1 text-sm text-slate-500">Saved predictions over the last seven days</p>
            {history.length ? (
              <div className="mt-6 flex h-56 items-end justify-between gap-2 sm:gap-4">
                {lastSevenDays.map((day) => (
                  <div key={day.date.toISOString()} className="flex h-full min-w-0 flex-1 flex-col items-center justify-end gap-3">
                    <span className="text-xs font-semibold text-slate-600">{day.count || ""}</span>
                    <div className="flex h-40 w-full items-end justify-center">
                      <div title={`${day.count} predictions`} className={`w-full max-w-10 rounded-t-lg ${day.count ? "bg-indigo-500" : "bg-slate-100"}`} style={{ height: `${day.count ? Math.max(8, (day.count / maxDailyCount) * 100) : 3}%` }} />
                    </div>
                    <span className="text-xs text-slate-500">{day.date.toLocaleDateString(undefined, { weekday: "short" })}</span>
                  </div>
                ))}
              </div>
            ) : (
              <EmptyState icon={Activity} title="No activity yet" description="Make predictions to populate this chart." />
            )}
          </section>

          <section className="surface p-6 xl:col-span-2">
            <h2 className="font-bold">Model configuration</h2>
            <p className="mt-1 text-sm text-slate-500">Current project setup</p>
            <div className="mt-5 space-y-4">
              {[
                ["Recognition classes", "49"],
                ["Frames per prediction", "32"],
                ["Pose landmarks", "33 per frame"],
                ["Hand landmarks", "2 × 21 per frame"],
                ["Architecture", "CNN + Transformer"],
                ["Input", "Video landmarks"],
              ].map(([label, value]) => (
                <div key={label} className="flex items-center justify-between gap-3 border-b border-slate-100 pb-3 last:border-0">
                  <span className="text-sm text-slate-500">{label}</span>
                  <span className="text-right text-sm font-semibold">{value}</span>
                </div>
              ))}
            </div>
            <button className="secondary-button mt-3 w-full" onClick={() => navigate("about")}>View project details <ChevronRight size={16} /></button>
          </section>
        </div>

        <div className="mt-6 grid gap-6 xl:grid-cols-2">
          <section className="surface p-6">
            <h2 className="font-bold">Most frequently predicted words</h2>
            <p className="mt-1 text-sm text-slate-500">Top five labels in saved history</p>
            {mostFrequentWords.length ? (
              <div className="mt-6 space-y-5">
                {mostFrequentWords.map((item) => (
                  <div key={item.word}>
                    <div className="mb-2 flex justify-between gap-3 text-sm">
                      <span className="font-semibold">{item.word}</span>
                      <span className="text-slate-500">{item.count} {item.count === 1 ? "prediction" : "predictions"}</span>
                    </div>
                    <div className="h-2.5 overflow-hidden rounded-full bg-slate-100">
                      <div className="h-full rounded-full bg-indigo-500" style={{ width: `${(item.count / maxWordCount) * 100}%` }} />
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <p className="mt-6 text-sm text-slate-500">Make predictions to see frequently predicted words.</p>
            )}
          </section>

          <section className="surface p-6">
            <h2 className="font-bold">Confidence distribution</h2>
            <p className="mt-1 text-sm text-slate-500">Groups of saved model confidence scores</p>
            {history.length ? (
              <>
                <div className="mt-6 flex h-5 overflow-hidden rounded-full bg-slate-100">
                  {confidenceGroups.map((group) => (
                    <div key={group.label} className={group.color} style={{ width: `${(group.count / history.length) * 100}%` }} title={`${group.label}: ${group.count}`} />
                  ))}
                </div>
                <div className="mt-6 space-y-4">
                  {confidenceGroups.map((group) => (
                    <div key={group.label} className="flex items-center justify-between gap-3">
                      <div className="flex items-center gap-3">
                        <span className={`h-3 w-3 rounded-full ${group.color}`} />
                        <span className="text-sm text-slate-600">{group.label}</span>
                      </div>
                      <span className="text-sm font-bold">{group.count} <span className="font-normal text-slate-400">({((group.count / history.length) * 100).toFixed(1)}%)</span></span>
                    </div>
                  ))}
                </div>
              </>
            ) : (
              <p className="mt-6 text-sm text-slate-500">Confidence analytics will appear after your first prediction.</p>
            )}
          </section>
        </div>

        <section className="surface mt-6 overflow-hidden">
          <div className="flex items-center justify-between gap-3 p-5">
            <div>
              <h2 className="font-bold">Latest activity</h2>
              <p className="mt-1 text-sm text-slate-500">Your recent saved predictions</p>
            </div>
            <button onClick={() => navigate("history")} className="text-sm font-semibold text-indigo-600">Open history</button>
          </div>
          {recentActivity.length ? <HistoryTable entries={recentActivity} /> : <EmptyState icon={FileText} title="No saved activity" description="Your prediction results will appear here." />}
        </section>
      </div>
    );
  }

  function renderTranslate() {
    return (
      <div className="page-enter">
        <PageTitle
          eyebrow="Recognition workspace"
          title="Live translation"
          description="Prepare your sign, record a short clip, and view the word predicted by your trained model."
          action={
            <span className={`inline-flex items-center gap-2 rounded-full px-3 py-2 text-xs font-semibold ${backendReady ? "bg-emerald-50 text-emerald-700" : "bg-rose-50 text-rose-700"}`}>
              {backendReady ? <Wifi size={15} /> : <WifiOff size={15} />}
              {backendReady ? "API connected" : "API offline"}
            </span>
          }
        />

        <div className="grid gap-6 xl:grid-cols-5">
          <section className="surface p-5 sm:p-6 xl:col-span-3">
            <div className="mb-4 flex items-center justify-between gap-3">
              <div>
                <h2 className="font-bold">Camera preview</h2>
                <p className="mt-1 text-sm text-slate-500">Keep both hands visible where possible</p>
              </div>
              <span className={`rounded-full px-3 py-1.5 text-xs font-semibold ${cameraReady ? "bg-emerald-50 text-emerald-700" : "bg-slate-100 text-slate-600"}`}>
                {cameraReady ? "Camera active" : "Camera off"}
              </span>
            </div>

            <div className="relative flex aspect-video items-center justify-center overflow-hidden rounded-2xl bg-slate-950">
              <video ref={videoRef} autoPlay muted playsInline className={`h-full w-full object-cover ${cameraReady ? "" : "hidden"}`} />

              {!cameraReady && (
                <div className="px-5 text-center text-white">
                  <CameraOff size={32} className="mx-auto mb-4" />
                  <p className="font-semibold">Camera preview</p>
                  <p className="mt-2 text-sm text-slate-400">Start your camera when ready.</p>
                </div>
              )}

              {countdown > 0 && (
                <div className="absolute inset-0 z-10 flex flex-col items-center justify-center bg-slate-950/75 text-white">
                  <p className="text-sm font-semibold uppercase tracking-[0.2em]">Get ready</p>
                  <p className="mt-2 text-7xl font-bold tabular-nums">{countdown}</p>
                  <p className="mt-3 text-sm text-slate-200">Position your hands in the frame</p>
                </div>
              )}

              {recording && (
                <div className="absolute left-3 top-3 flex items-center gap-2 rounded-full bg-red-600 px-3 py-2 text-xs font-bold text-white">
                  <span className="h-2 w-2 animate-pulse rounded-full bg-white" /> RECORDING
                </div>
              )}

              {loading && (
                <div className="absolute inset-0 flex flex-col items-center justify-center bg-slate-950/70 text-white">
                  <LoaderCircle size={36} className="animate-spin" />
                  <p className="mt-3 font-semibold">Analyzing sign...</p>
                  <p className="mt-1 text-sm text-slate-300">Waiting for model prediction</p>
                </div>
              )}
            </div>

            <div className="mt-5 flex flex-wrap gap-3">
              {!cameraReady ? (
                <button onClick={startCamera} disabled={!backendReady || loading} className="primary-button">
                  <Camera size={18} /> Start camera
                </button>
              ) : (
                <>
                  <button onClick={recordAndPredict} disabled={!backendReady || recording || loading || countdown > 0} className="primary-button">
                    {recording || loading ? <LoaderCircle size={17} className="animate-spin" /> : <Play size={17} />}
                    {countdown > 0 ? `Starting in ${countdown}...` : recording ? "Recording..." : loading ? "Analyzing..." : "Record & predict"}
                  </button>
                  <button onClick={stopCamera} className="secondary-button border-red-200 text-red-600 hover:bg-red-50">
                    <CameraOff size={17} /> Stop camera
                  </button>
                </>
              )}
              <button onClick={resetPrediction} disabled={recording || loading || countdown > 0} className="secondary-button">
                <RotateCcw size={16} /> Reset result
              </button>
            </div>

            <div className="mt-5 flex gap-3 rounded-xl bg-slate-50 p-4">
              <ShieldCheck size={19} className="mt-0.5 shrink-0 text-indigo-600" />
              <p className="text-xs leading-5 text-slate-600">
                The browser sends the recorded clip to your local Flask API. Saved history contains prediction text, confidence, and timestamp.
              </p>
            </div>

            {error && (
              <div className="mt-5 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-700">
                <p className="font-bold">Unable to complete the request</p>
                <p className="mt-1 break-words">{error}</p>
                {!backendReady && <button onClick={refreshBackend} className="mt-3 font-semibold underline">Retry backend connection</button>}
              </div>
            )}
          </section>

          <section className="surface p-5 sm:p-6 xl:col-span-2">
            <h2 className="font-bold">Prediction results</h2>
            <p className="mt-1 text-sm text-slate-500">Output from the trained model</p>

            {result ? (
              <div className="mt-6">
                <div className="rounded-2xl bg-indigo-50 p-5">
                  <div className="flex items-center gap-2 text-sm font-semibold text-indigo-700">
                    <CheckCircle2 size={18} />
                    {result.displayed_word === "Uncertain - try again" ? "Low-confidence result" : "Predicted word"}
                  </div>
                  <p className="mt-3 break-words text-3xl font-bold text-indigo-950">{result.displayed_word}</p>
                  <div className="mt-5 flex items-end justify-between gap-3">
                    <span className="text-sm text-slate-600">Model confidence</span>
                    <span className="text-xl font-bold text-indigo-700">{Number(result.confidence).toFixed(2)}%</span>
                  </div>
                  <div className="mt-2 h-2 overflow-hidden rounded-full bg-white">
                    <div className="h-full rounded-full bg-indigo-600" style={{ width: `${Math.min(100, Math.max(0, Number(result.confidence) || 0))}%` }} />
                  </div>
                </div>

                <button onClick={copyPrediction} className="secondary-button mt-4 w-full">
                  {copied ? <Check size={17} /> : <Copy size={17} />}
                  {copied ? "Copied!" : "Copy prediction"}
                </button>

                <h3 className="mb-4 mt-7 font-bold">Top predictions</h3>
                <div className="space-y-4">
                  {(result.top_predictions || []).map((item, index) => (
                    <div key={`${item.word}-${index}`}>
                      <div className="mb-2 flex items-center justify-between gap-3 text-sm">
                        <span className="font-medium"><span className="mr-2 text-slate-400">0{index + 1}</span>{item.word}</span>
                        <span className="font-semibold text-slate-600">{Number(item.confidence).toFixed(2)}%</span>
                      </div>
                      <div className="h-2 overflow-hidden rounded-full bg-slate-100">
                        <div className="h-full rounded-full bg-indigo-500" style={{ width: `${Math.min(100, Math.max(0, Number(item.confidence) || 0))}%` }} />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            ) : (
              <EmptyState icon={Clipboard} title="Ready to translate" description="Start your camera, perform a sign, and select Record & predict." />
            )}
          </section>
        </div>
      </div>
    );
  }

  function renderHistory() {
    return (
      <div className="page-enter">
        <PageTitle
          eyebrow="Your activity"
          title="Prediction history"
          description="Search saved predictions or export them to a CSV file. History is stored in this browser."
          action={
            <div className="flex flex-wrap gap-2">
              <button onClick={exportHistoryCSV} disabled={!history.length} className="secondary-button">
                <Download size={16} /> Export CSV
              </button>
              {history.length > 0 && (
                <button onClick={clearHistory} className="secondary-button border-red-200 text-red-600 hover:bg-red-50">
                  <Trash2 size={16} /> Clear history
                </button>
              )}
            </div>
          }
        />

        <div className="mb-5 grid gap-4 sm:grid-cols-3">
          <StatCard icon={Activity} label="Saved predictions" value={history.length} note="Total saved records" />
          <StatCard icon={Languages} label="Unique words" value={uniqueWords} note="Distinct predicted labels" tint="violet" />
          <StatCard icon={Zap} label="Average confidence" value={`${averageConfidence.toFixed(1)}%`} note="Mean saved confidence" tint="emerald" />
        </div>

        <section className="surface overflow-hidden">
          <div className="flex flex-col gap-3 border-b border-slate-100 p-5 sm:flex-row">
            <div className="relative flex-1">
              <Search size={17} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
              <input value={searchTerm} onChange={(event) => setSearchTerm(event.target.value)} placeholder="Search predicted words..." className="w-full rounded-xl border border-slate-200 py-3 pl-10 pr-3 text-sm outline-none focus:border-indigo-400 focus:ring-2 focus:ring-indigo-100" />
            </div>
            <select value={filter} onChange={(event) => setFilter(event.target.value)} className="rounded-xl border border-slate-200 bg-white px-4 py-3 text-sm outline-none focus:border-indigo-400">
              <option value="all">All confidence levels</option>
              <option value="high">High confidence (80%+)</option>
              <option value="low">Low confidence (below 60%)</option>
            </select>
          </div>

          {filteredHistory.length ? (
            <HistoryTable entries={filteredHistory} />
          ) : (
            <EmptyState
              icon={FileText}
              title={history.length ? "No matching predictions" : "No saved predictions yet"}
              description={history.length ? "Try another search term or filter." : "Your saved predictions will appear here after your first translation."}
              action={!history.length ? <button className="primary-button" onClick={() => navigate("translate")}><Camera size={17} /> Start translating</button> : null}
            />
          )}

          <div className="border-t border-slate-100 px-5 py-4 text-xs text-slate-500">
            Showing {filteredHistory.length} of {history.length} saved predictions.
          </div>
        </section>
      </div>
    );
  }

  function renderAbout() {
    const technologies = [
      { icon: Video, title: "MediaPipe", text: "Extracts pose and hand landmarks from video frames." },
      { icon: Activity, title: "CNN + Transformer", text: "Learns landmark patterns and temporal relationships across frames." },
      { icon: Database, title: "Amrita SLR", text: "The selected dataset for the word-level recognition workflow." },
      { icon: Code2, title: "React + Flask", text: "React provides the interface; Flask serves trained-model predictions." },
    ];

    return (
      <div className="page-enter">
        <PageTitle eyebrow="Project information" title="About the project" description="An Indian Sign Language word-recognition system combining landmark extraction, a CNN–Transformer model, and a web-based interface." />

        <section className="surface overflow-hidden">
          <div className="bg-gradient-to-r from-indigo-700 to-violet-700 p-7 text-white sm:p-9">
            <div className="mb-4 inline-flex rounded-xl bg-white/15 p-3"><Languages size={28} /></div>
            <h2 className="text-2xl font-bold sm:text-3xl">Indian Sign Language Translator</h2>
            <p className="mt-4 max-w-3xl text-sm leading-7 text-indigo-100 sm:text-base">
              The system recognizes selected ISL signs from short video clips. MediaPipe extracts pose and hand landmarks, and the trained landmark-based CNN–Transformer predicts a word from the sequence.
            </p>
          </div>
          <div className="grid gap-6 p-6 sm:grid-cols-3 sm:p-8">
            <div><p className="text-sm text-slate-500">Recognition classes</p><p className="mt-2 text-3xl font-bold">49</p><p className="mt-2 text-sm text-slate-500">Word labels in the current model</p></div>
            <div><p className="text-sm text-slate-500">Frames per clip</p><p className="mt-2 text-3xl font-bold">32</p><p className="mt-2 text-sm text-slate-500">Sampled frames per prediction</p></div>
            <div><p className="text-sm text-slate-500">Model input</p><p className="mt-2 text-3xl font-bold">Landmarks</p><p className="mt-2 text-sm text-slate-500">Pose and hand coordinates over time</p></div>
          </div>
        </section>

        <section className="mt-8">
          <h2 className="text-xl font-bold">How the system works</h2>
          <div className="mt-5 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {[
              ["01", "Video capture", "Capture a short sign video through the browser camera."],
              ["02", "Landmark extraction", "MediaPipe extracts 33 pose landmarks and 21 landmarks per hand."],
              ["03", "CNN–Transformer", "The model processes the landmark sequence to calculate class scores."],
              ["04", "Word prediction", "The API returns a predicted label, confidence, and top alternatives."],
            ].map(([number, title, text]) => (
              <div className="surface p-5" key={number}>
                <span className="text-sm font-bold text-indigo-600">STEP {number}</span>
                <h3 className="mt-4 font-bold">{title}</h3>
                <p className="mt-2 text-sm leading-6 text-slate-500">{text}</p>
              </div>
            ))}
          </div>
        </section>

        <section className="mt-8">
          <h2 className="text-xl font-bold">Technology stack</h2>
          <div className="mt-5 grid gap-4 sm:grid-cols-2">
            {technologies.map((item) => {
              const Icon = item.icon;
              return (
                <div className="surface flex gap-4 p-5" key={item.title}>
                  <div className="h-fit rounded-xl bg-indigo-50 p-3 text-indigo-600"><Icon size={22} /></div>
                  <div><h3 className="font-bold">{item.title}</h3><p className="mt-2 text-sm leading-6 text-slate-500">{item.text}</p></div>
                </div>
              );
            })}
          </div>
        </section>

        <section className="surface mt-8 flex flex-col justify-between gap-5 p-6 sm:flex-row sm:items-center sm:p-8">
          <div><h2 className="font-bold">Try the recognition system</h2><p className="mt-2 text-sm text-slate-500">Open the live translator to test your trained model.</p></div>
          <button onClick={() => navigate("translate")} className="primary-button"><Camera size={17} /> Start translating</button>
        </section>
      </div>
    );
  }

  const activeNav = NAVIGATION.find((item) => item.id === page);

  return (
    <div className="app-shell">
      {mobileMenu && (
        <button aria-label="Close navigation overlay" className="fixed inset-0 z-40 bg-slate-950/30 lg:hidden" onClick={() => setMobileMenu(false)} />
      )}

      <aside className={`fixed inset-y-0 left-0 z-50 flex w-64 flex-col border-r border-slate-200 bg-white px-4 py-5 transition-transform duration-200 lg:translate-x-0 ${mobileMenu ? "translate-x-0" : "-translate-x-full"}`}>
        <div className="flex items-center justify-between px-2">
          <button onClick={() => navigate("home")} className="flex items-center gap-3 text-left">
            <div className="rounded-xl bg-indigo-600 p-2.5 text-white"><Languages size={23} /></div>
            <div><p className="font-bold tracking-tight text-slate-900">Signa<span className="text-indigo-600">Flow</span></p><p className="text-xs text-slate-500">ISL Translator</p></div>
          </button>
          <button onClick={() => setMobileMenu(false)} className="rounded-lg p-2 text-slate-500 hover:bg-slate-100 lg:hidden" aria-label="Close menu"><X size={19} /></button>
        </div>

        <div className="mt-10 px-3 text-[10px] font-bold uppercase tracking-[0.18em] text-slate-400">Workspace</div>
        <nav className="mt-3 space-y-1">
          {NAVIGATION.map((item) => {
            const Icon = item.icon;
            return (
              <button key={item.id} onClick={() => navigate(item.id)} className={`sidebar-link ${page === item.id ? "active" : ""}`}>
                <Icon size={19} /><span className="flex-1 text-sm">{item.label}</span>{page === item.id && <ChevronRight size={16} />}
              </button>
            );
          })}
        </nav>

        <div className="mt-auto">
          <div className="mb-4 rounded-2xl border border-indigo-100 bg-indigo-50/80 p-4">
            <div className="mb-3 flex items-center gap-2 text-indigo-700"><Sparkles size={17} /><span className="text-sm font-bold">Project snapshot</span></div>
            <p className="text-xs leading-5 text-slate-600">Landmark-based CNN–Transformer with 49 recognition classes.</p>
            <button onClick={() => navigate("about")} className="mt-3 flex items-center gap-1 text-xs font-bold text-indigo-700">Learn more <ChevronRight size={14} /></button>
          </div>
          <div className="flex items-center gap-3 rounded-xl px-2 py-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-full bg-violet-100 font-bold text-violet-700">IS</div>
            <div className="min-w-0 flex-1"><p className="truncate text-sm font-semibold">ISL Recognition</p><p className="text-xs text-slate-500">Final-year project</p></div>
            <span title={backendReady ? "Backend connected" : "Backend offline"} className={`h-2.5 w-2.5 rounded-full ${backendReady ? "bg-emerald-500" : "bg-amber-400"}`} />
          </div>
        </div>
      </aside>

      <div className="min-h-screen lg:pl-64">
        <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/90 backdrop-blur">
          <div className="flex min-h-[72px] items-center justify-between gap-3 px-4 sm:px-7">
            <div className="flex items-center gap-3">
              <button onClick={() => setMobileMenu(true)} className="rounded-xl border border-slate-200 p-2.5 text-slate-600 hover:bg-slate-50 lg:hidden" aria-label="Open navigation"><Menu size={20} /></button>
              <div><p className="text-sm font-bold text-slate-900">{activeNav?.label || "Home"}</p><p className="mt-0.5 hidden text-xs text-slate-500 sm:block">Indian Sign Language Recognition System</p></div>
            </div>

            <div className="flex items-center gap-2 sm:gap-3">
              <div className={`hidden items-center gap-2 rounded-full px-3 py-2 text-xs font-semibold sm:flex ${backendReady ? "bg-emerald-50 text-emerald-700" : "bg-amber-50 text-amber-700"}`}>
                <span className={`h-2 w-2 rounded-full ${backendReady ? "bg-emerald-500" : "bg-amber-500"}`} />
                {backendReady ? "API online" : "API offline"}
              </div>
              <button onClick={() => setDarkMode((previous) => !previous)} title={darkMode ? "Switch to light mode" : "Switch to dark mode"} aria-label={darkMode ? "Switch to light mode" : "Switch to dark mode"} className="rounded-xl border border-slate-200 p-2.5 text-slate-600 hover:bg-slate-50">
                {darkMode ? <Sun size={18} /> : <Moon size={18} />}
              </button>
              <button onClick={refreshBackend} title="Check backend connection" aria-label="Refresh backend status" className="rounded-xl border border-slate-200 p-2.5 text-slate-500 hover:bg-slate-50"><RotateCcw size={17} /></button>
              <button onClick={() => navigate("translate")} className="primary-button px-3 py-2.5 text-sm sm:px-4"><Camera size={16} /><span className="hidden sm:inline">Translate</span></button>
            </div>
          </div>
        </header>

        <main className="mx-auto max-w-[1500px] px-4 py-6 sm:px-7 sm:py-8 lg:px-9">
          {page === "home" && renderHome()}
          {page === "dashboard" && renderDashboard()}
          {page === "translate" && renderTranslate()}
          {page === "history" && renderHistory()}
          {page === "about" && renderAbout()}

          <footer className="mt-10 flex flex-col justify-between gap-2 border-t border-slate-200 py-5 text-xs text-slate-500 sm:flex-row sm:items-center">
            <p>© {new Date().getFullYear()} SignaFlow · ISL Recognition Project</p>
            <p className="flex items-center gap-2"><span className={`h-2 w-2 rounded-full ${backendReady ? "bg-emerald-500" : "bg-amber-500"}`} />{backendReady ? "Flask API connected" : "Waiting for Flask API"}</p>
          </footer>
        </main>
      </div>
    </div>
  );
}
