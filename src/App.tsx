import { Menu } from "lucide-react";
import { lazy, Suspense, useState } from "react";
import { Route, Routes, useLocation } from "react-router-dom";
import { NAV, Sidebar } from "./components/layout/Sidebar";
import { Spinner } from "./components/ui";

const Overview = lazy(() => import("./pages/Overview"));
const Simulator = lazy(() => import("./pages/Simulator"));
const Mechanics = lazy(() => import("./pages/Mechanics"));
const Entanglement = lazy(() => import("./pages/Entanglement"));
const QuantumML = lazy(() => import("./pages/QuantumML"));
const Benchmark = lazy(() => import("./pages/Benchmark"));
const CircuitBuilder = lazy(() => import("./pages/CircuitBuilder"));
const Reports = lazy(() => import("./pages/Reports"));
const SettingsPage = lazy(() => import("./pages/Settings"));

export default function App() {
  const [open, setOpen] = useState(false);
  const loc = useLocation();
  const current = NAV.find((n) => (n.to === "/" ? loc.pathname === "/" : loc.pathname.startsWith(n.to)));
  return (
    <div className="min-h-full">
      <Sidebar open={open} onNavigate={() => setOpen(false)} />
      {open && <div className="fixed inset-0 z-30 bg-black/50 lg:hidden" onClick={() => setOpen(false)} />}
      <div className="lg:pl-64">
        <header className="sticky top-0 z-20 flex items-center gap-3 border-b border-white/[0.05] bg-ink-950/70 px-4 py-2.5 backdrop-blur lg:px-8">
          <button className="btn-ghost -ml-2 p-1.5 lg:hidden" onClick={() => setOpen(true)} aria-label="Open navigation">
            <Menu className="h-5 w-5" />
          </button>
          <div className="text-[12px] text-slate-500">
            Quantum Intelligence Lab <span className="mx-1.5 text-slate-700">/</span>
            <span className="text-slate-300">{current?.label ?? "Not found"}</span>
          </div>
        </header>
        <main className="mx-auto max-w-[1500px] px-4 py-6 lg:px-8">
          <Suspense fallback={<div className="py-20 text-center"><Spinner label="Loading module…" /></div>}>
            <Routes>
              <Route path="/" element={<Overview />} />
              <Route path="/simulator" element={<Simulator />} />
              <Route path="/mechanics" element={<Mechanics />} />
              <Route path="/entanglement" element={<Entanglement />} />
              <Route path="/qml" element={<QuantumML />} />
              <Route path="/benchmark" element={<Benchmark />} />
              <Route path="/builder" element={<CircuitBuilder />} />
              <Route path="/reports" element={<Reports />} />
              <Route path="/settings" element={<SettingsPage />} />
              <Route path="*" element={<div className="py-20 text-center text-slate-400">Page not found.</div>} />
            </Routes>
          </Suspense>
        </main>
      </div>
    </div>
  );
}
