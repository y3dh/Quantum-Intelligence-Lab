import { createContext, ReactNode, useCallback, useContext, useEffect, useState } from "react";
import { api } from "../api/client";
import type { Settings } from "../api/types";

const DEFAULTS: Settings = { default_shots: 1024, default_seed: 42, auto_save_ml: true, max_qubits_builder: 8, plot_precision: 4 };

const Ctx = createContext<{ settings: Settings; reload: () => void; online: boolean | null }>({ settings: DEFAULTS, reload: () => {}, online: null });

export function SettingsProvider({ children }: { children: ReactNode }) {
  const [settings, setSettings] = useState<Settings>(DEFAULTS);
  const [online, setOnline] = useState<boolean | null>(null);
  const reload = useCallback(() => {
    api.get<Settings>("/api/settings").then((s) => { setSettings(s); setOnline(true); }).catch(() => setOnline(false));
  }, []);
  useEffect(() => {
    reload();
    const t = setInterval(() => api.get("/api/health").then(() => setOnline(true)).catch(() => setOnline(false)), 15000);
    return () => clearInterval(t);
  }, [reload]);
  return <Ctx.Provider value={{ settings, reload, online }}>{children}</Ctx.Provider>;
}

export const useSettings = () => useContext(Ctx);
