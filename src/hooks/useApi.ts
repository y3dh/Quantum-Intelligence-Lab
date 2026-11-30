import { useCallback, useEffect, useRef, useState } from "react";

/** Run an async action, tracking loading / error state. Results of superseded calls are discarded. */
export function useAction<A extends unknown[], T>(fn: (...args: A) => Promise<T>) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const counter = useRef(0);
  const fnRef = useRef(fn);
  fnRef.current = fn; // always call the latest closure

  const run = useCallback(async (...args: A) => {
    const id = ++counter.current;
    setLoading(true);
    setError(null);
    try {
      const r = await fnRef.current(...args);
      if (id === counter.current) setData(r);
      return r;
    } catch (e) {
      if (id === counter.current) setError(e instanceof Error ? e.message : String(e));
      return null;
    } finally {
      if (id === counter.current) setLoading(false);
    }
  }, []);
  return { data, error, loading, run, setData, setError };
}

/** Fetch on mount and whenever `deps` change. */
export function useFetch<T>(fn: () => Promise<T>, deps: unknown[] = []) {
  const a = useAction(fn);
  const { run } = a;
  useEffect(() => {
    run();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return a;
}

/** Debounce a rapidly changing value (e.g. slider) before triggering computation. */
export function useDebounced<T>(value: T, ms = 300): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}

/** Simple frame player for animations. */
export function usePlayer(nFrames: number, fps = 20) {
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  useEffect(() => { setFrame(0); }, [nFrames]);
  useEffect(() => {
    if (!playing || nFrames < 2) return;
    const t = setInterval(() => setFrame((f) => {
      if (f >= nFrames - 1) { setPlaying(false); return f; }
      return f + 1;
    }), 1000 / fps);
    return () => clearInterval(t);
  }, [playing, nFrames, fps]);
  const toggle = () => { if (!playing && frame >= nFrames - 1) setFrame(0); setPlaying((p) => !p); };
  return { frame, setFrame, playing, toggle, setPlaying };
}
