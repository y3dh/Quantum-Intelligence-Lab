import { Atom, BrainCircuit, Cpu, FileText, LayoutDashboard, Link2, Scale, Settings, Waves } from "lucide-react";
import { NavLink } from "react-router-dom";
import { useSettings } from "../../lib/settings";

export const NAV = [
  { to: "/", label: "Overview", icon: LayoutDashboard },
  { to: "/simulator", label: "Quantum Simulator", icon: Atom },
  { to: "/mechanics", label: "Quantum Mechanics", icon: Waves },
  { to: "/entanglement", label: "Entanglement Lab", icon: Link2 },
  { to: "/qml", label: "Quantum ML", icon: BrainCircuit },
  { to: "/benchmark", label: "Classical vs Quantum", icon: Scale },
  { to: "/builder", label: "Circuit Builder", icon: Cpu },
  { to: "/reports", label: "Research Reports", icon: FileText },
  { to: "/settings", label: "Settings", icon: Settings },
];

export function Sidebar({ open, onNavigate }: { open: boolean; onNavigate: () => void }) {
  const { online } = useSettings();
  return (
    <aside className={`fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-white/[0.06] bg-ink-900/95 backdrop-blur transition-transform lg:translate-x-0 ${open ? "translate-x-0" : "-translate-x-full"}`}>
      <div className="flex items-center gap-3 px-5 py-5">
        <svg viewBox="0 0 64 64" className="h-9 w-9">
          <circle cx="32" cy="32" r="18" fill="none" stroke="#22d3ee" strokeWidth="3" />
          <ellipse cx="32" cy="32" rx="18" ry="7" fill="none" stroke="#a78bfa" strokeWidth="2" />
          <line x1="32" y1="32" x2="43" y2="20" stroke="#e2e8f0" strokeWidth="3" strokeLinecap="round" />
          <circle cx="43" cy="20" r="3.5" fill="#22d3ee" />
        </svg>
        <div>
          <div className="text-[15px] font-semibold leading-tight text-white">Quantum Intelligence</div>
          <div className="text-[11px] uppercase tracking-[0.18em] text-quantum-cyan/80">Research Lab</div>
        </div>
      </div>
      <nav className="flex-1 space-y-0.5 overflow-y-auto px-3 py-2">
        {NAV.map(({ to, label, icon: Icon }) => (
          <NavLink
            key={to}
            to={to}
            end={to === "/"}
            onClick={onNavigate}
            className={({ isActive }) =>
              `group flex items-center gap-3 rounded-lg px-3 py-2 text-[13.5px] transition ${isActive
                ? "bg-gradient-to-r from-quantum-cyan/15 to-transparent text-white shadow-[inset_2px_0_0_#22d3ee]"
                : "text-slate-400 hover:bg-white/[0.03] hover:text-slate-200"}`}
          >
            <Icon className="h-4 w-4 shrink-0" />
            {label}
          </NavLink>
        ))}
      </nav>
      <div className="border-t border-white/[0.06] px-5 py-4 text-[11px] text-slate-500">
        <div className="flex items-center gap-2">
          <span className={`h-2 w-2 rounded-full ${online === null ? "bg-slate-500" : online ? "bg-emerald-400" : "bg-rose-500"}`} />
          {online === null ? "Connecting…" : online ? "Simulation backend online" : "Backend offline"}
        </div>
        <div className="mt-1.5">All results: classical simulation</div>
      </div>
    </aside>
  );
}
