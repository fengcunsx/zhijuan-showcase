import { useRef, useState, type CSSProperties } from "react";

export function usePanelWidth(key: string, minimum: number, maximum: number) {
  const [width, setWidth] = useState<number | null>(() => {
    try {
      const saved = localStorage.getItem(key);
      const value = saved === null ? NaN : Number(saved);
      return Number.isFinite(value) && value >= minimum && value <= maximum ? value : null;
    } catch {
      return null;
    }
  });

  function resize(next: number) {
    const value = Math.round(Math.min(maximum, Math.max(minimum, next)));
    setWidth(value);
    try { localStorage.setItem(key, String(value)); } catch { /* The width still applies for this page. */ }
  }

  return { width, resize, minimum, maximum };
}

export function widthPreference(variable: string, width: number | null): CSSProperties {
  return width === null ? {} : { [variable]: `${width}px` } as CSSProperties;
}

type PanelWidth = ReturnType<typeof usePanelWidth>;

export function PanelResizeHandle({ panel, controls, label, edge }: {
  panel: PanelWidth; controls: string; label: string; edge: "start" | "end";
}) {
  const drag = useRef<{ pointer: number; startX: number; startWidth: number } | null>(null);
  const direction = edge === "end" ? 1 : -1;

  function actualWidth(handle: HTMLDivElement) {
    return handle.parentElement?.getBoundingClientRect().width ?? panel.minimum;
  }

  return (
    <div className={`panel-resize-handle panel-resize-${edge}`} role="separator" tabIndex={0}
      aria-orientation="vertical" aria-controls={controls} aria-label={label}
      aria-valuemin={panel.minimum} aria-valuemax={panel.maximum} aria-valuenow={panel.width ?? undefined}
      onPointerDown={(event) => {
        if (event.button !== 0 || drag.current) return;
        event.preventDefault();
        event.currentTarget.focus({ preventScroll: true });
        event.currentTarget.setPointerCapture(event.pointerId);
        drag.current = { pointer: event.pointerId, startX: event.clientX, startWidth: actualWidth(event.currentTarget) };
      }}
      onPointerMove={(event) => {
        const start = drag.current;
        if (start?.pointer === event.pointerId) {
          panel.resize(start.startWidth + (event.clientX - start.startX) * direction);
        }
      }}
      onLostPointerCapture={() => { drag.current = null; }}
      onKeyDown={(event) => {
        const step = event.shiftKey ? 32 : 12;
        const delta = event.key === "ArrowRight" ? step : event.key === "ArrowLeft" ? -step : 0;
        if (!delta) return;
        event.preventDefault();
        panel.resize(actualWidth(event.currentTarget) + delta * direction);
      }} />
  );
}
