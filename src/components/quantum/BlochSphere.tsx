import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

/**
 * Interactive Bloch sphere (Three.js).
 * Bloch axes → scene axes: x (toward viewer) → +Z, y (right) → +X, z (up) → +Y.
 * The arrow length equals |r|; |r| < 1 indicates a mixed reduced state (e.g. entanglement).
 */
const toScene = (v: [number, number, number]) => new THREE.Vector3(v[1], v[2], v[0]);

function textSprite(text: string, color = "#cbd5e1") {
  const c = document.createElement("canvas");
  c.width = 128; c.height = 64;
  const ctx = c.getContext("2d")!;
  ctx.font = "500 34px 'JetBrains Mono', monospace";
  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, 64, 32);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false }));
  s.scale.set(0.42, 0.21, 1);
  return s;
}

export function BlochSphere({ vector, size = 220, label }: { vector: [number, number, number]; size?: number; label?: string }) {
  const mount = useRef<HTMLDivElement>(null);
  const target = useRef(toScene(vector));
  const api = useRef<{ arrow: THREE.Group } | null>(null);

  useEffect(() => { target.current = toScene(vector); }, [vector]);

  useEffect(() => {
    const el = mount.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(size, size);
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 100);
    camera.position.set(2.6, 1.7, 3.4);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enablePan = false;
    controls.enableZoom = false;
    controls.enableDamping = true;

    // Sphere shell + wire
    scene.add(new THREE.Mesh(new THREE.SphereGeometry(1, 48, 32),
      new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.045, depthWrite: false })));
    scene.add(new THREE.LineSegments(new THREE.WireframeGeometry(new THREE.SphereGeometry(1, 16, 10)),
      new THREE.LineBasicMaterial({ color: 0x334155, transparent: true, opacity: 0.35 })));
    const circle = (rotX: number, rotY: number, color: number, opacity: number) => {
      const pts = Array.from({ length: 129 }, (_, i) => {
        const t = (i / 128) * Math.PI * 2;
        return new THREE.Vector3(Math.cos(t), 0, Math.sin(t));
      });
      const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineBasicMaterial({ color, transparent: true, opacity }));
      l.rotation.set(rotX, rotY, 0);
      scene.add(l);
    };
    circle(0, 0, 0x22d3ee, 0.55);           // equator
    circle(Math.PI / 2, 0, 0x64748b, 0.35);  // meridians
    circle(Math.PI / 2, Math.PI / 2, 0x64748b, 0.35);

    // Axes
    const axis = (dir: [number, number, number], color: number) => {
      const g = new THREE.BufferGeometry().setFromPoints([toScene(dir).multiplyScalar(-1.15), toScene(dir).multiplyScalar(1.15)]);
      scene.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.5 })));
    };
    axis([1, 0, 0], 0x94a3b8); axis([0, 1, 0], 0x94a3b8); axis([0, 0, 1], 0x94a3b8);
    const labels: [string, [number, number, number], string][] = [
      ["|0⟩", [0, 0, 1.32], "#e2e8f0"], ["|1⟩", [0, 0, -1.32], "#e2e8f0"],
      ["|+⟩", [1.35, 0, 0], "#94a3b8"], ["|−⟩", [-1.35, 0, 0], "#64748b"],
      ["|+i⟩", [0, 1.38, 0], "#94a3b8"], ["|−i⟩", [0, -1.38, 0], "#64748b"],
    ];
    for (const [t, p, c] of labels) {
      const s = textSprite(t, c);
      s.position.copy(toScene(p));
      scene.add(s);
    }

    // State arrow (shaft + head), oriented along +Y then rotated toward target.
    const arrow = new THREE.Group();
    const mat = new THREE.MeshBasicMaterial({ color: 0xa78bfa });
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 1, 12), mat);
    const head = new THREE.Mesh(new THREE.ConeGeometry(0.065, 0.16, 20), mat);
    arrow.add(shaft, head);
    const tip = new THREE.Mesh(new THREE.SphereGeometry(0.045, 16, 12), new THREE.MeshBasicMaterial({ color: 0x22d3ee }));
    scene.add(arrow, tip);
    api.current = { arrow };

    const current = target.current.clone();
    const up = new THREE.Vector3(0, 1, 0);
    let raf = 0;
    const tick = () => {
      current.lerp(target.current, 0.14);
      const len = current.length();
      if (len > 1e-3) {
        arrow.visible = true;
        arrow.quaternion.setFromUnitVectors(up, current.clone().normalize());
        const shaftLen = Math.max(len - 0.16, 0.001);
        shaft.scale.set(1, shaftLen, 1);
        shaft.position.set(0, shaftLen / 2, 0);
        head.position.set(0, shaftLen + 0.08, 0);
        head.visible = len > 0.18;
      } else arrow.visible = false;
      tip.position.copy(current);
      controls.update();
      renderer.render(scene, camera);
      raf = requestAnimationFrame(tick);
    };
    tick();

    return () => {
      cancelAnimationFrame(raf);
      controls.dispose();
      scene.traverse((o) => {
        const m = o as THREE.Mesh;
        m.geometry?.dispose?.();
        const mm = m.material as THREE.Material | THREE.Material[] | undefined;
        if (Array.isArray(mm)) mm.forEach((x) => x.dispose()); else mm?.dispose?.();
      });
      renderer.dispose();
      el.removeChild(renderer.domElement);
    };
  }, [size]);

  const [x, y, z] = vector;
  const r = Math.sqrt(x * x + y * y + z * z);
  const theta = Math.acos(Math.max(-1, Math.min(1, r > 1e-9 ? z / r : 1)));
  const phi = Math.atan2(y, x);
  return (
    <div className="flex flex-col items-center">
      {label && <div className="mb-1 text-xs font-medium text-slate-300">{label}</div>}
      <div ref={mount} style={{ width: size, height: size }} className="cursor-grab active:cursor-grabbing" />
      <div className="mt-1 grid grid-cols-3 gap-x-3 font-mono text-[10.5px] text-slate-400">
        <span>x {x.toFixed(3)}</span><span>y {y.toFixed(3)}</span><span>z {z.toFixed(3)}</span>
        <span>|r| {r.toFixed(3)}</span><span>θ {(theta / Math.PI).toFixed(3)}π</span><span>φ {(phi / Math.PI).toFixed(3)}π</span>
      </div>
    </div>
  );
}
