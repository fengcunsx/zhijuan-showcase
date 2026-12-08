import { useCallback, useEffect, useRef, useState } from "react";
import { api, connectionError } from "./client";
import { SessionHistory } from "./sessionHistory";
import type { Operation, SequencedRecord, SessionSnapshot } from "./types";

export interface SessionView {
  records: SequencedRecord[];
  progress: string[];
  snapshot: SessionSnapshot | null;
  busy: Operation | null;
  connected: boolean;
  loading: boolean;
  error: string;
  refresh: () => void;
}

/** Rejoin the persisted transcript and reload actions on first connect and reconnect. */
export function useSession(sid: string | null, onMemoryUpdated?: (revision: string) => void): SessionView {
  const [records, setRecords] = useState<SequencedRecord[]>([]);
  const [progress, setProgress] = useState<string[]>([]);
  const [snapshot, setSnapshot] = useState<SessionSnapshot | null>(null);
  const [busy, setBusy] = useState<Operation | null>(null);
  const [connected, setConnected] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const reload = useRef<(() => void) | null>(null);
  const refresh = useCallback(() => reload.current?.(), []);

  useEffect(() => {
    setRecords([]);
    setProgress([]);
    setSnapshot(null);
    setBusy(null);
    setConnected(false);
    setError("");
    setLoading(Boolean(sid));
    if (!sid) return;

    let live = true;
    let busyVersion = 0;
    let snapshotInFlight = false;
    let snapshotQueued = false;
    let historyInFlight = false;
    let historyQueued = false;
    const transcript = new SessionHistory();

    function append(items: SequencedRecord[]) {
      const ready = transcript.append(items);
      if (ready.length) setRecords((current) => [...current, ...ready]);
    }

    function readHistory(sessionId: string) {
      if (historyInFlight) {
        historyQueued = true;
        return;
      }
      historyInFlight = true;
      void api.history(sessionId, transcript.cursor).then((items) => {
        if (live) append(items);
      }).catch((error: Error) => {
        if (live) setError(connectionError(error));
      }).finally(() => {
        historyInFlight = false;
        if (!live) return;
        setLoading(false);
        if (historyQueued) {
          historyQueued = false;
          readHistory(sessionId);
        }
      });
    }

    function readSnapshot(sessionId: string) {
      if (snapshotInFlight) {
        snapshotQueued = true;
        return;
      }
      snapshotInFlight = true;
      const observedBusy = busyVersion;
      void api.session(sessionId).then((value) => {
        if (!live) return;
        setSnapshot(value);
        setError("");
        if (busyVersion === observedBusy) setBusy(value.busy ? value.operation ?? "message" : null);
      }).catch((error: Error) => {
        if (live) setError(connectionError(error));
      }).finally(() => {
        snapshotInFlight = false;
        if (live && snapshotQueued) {
          snapshotQueued = false;
          readSnapshot(sessionId);
        }
      });
    }

    reload.current = () => readSnapshot(sid);
    readHistory(sid);
    readSnapshot(sid);
    const close = api.subscribe(sid, (event) => {
      if (!live) return;
      switch (event.type) {
        case "record":
          append([{ seq: event.seq, record: event.record }]);
          if (transcript.hasGap) readHistory(sid);
          setProgress([]);
          readSnapshot(sid);
          break;
        case "progress":
          setProgress((current) => [...current.slice(-49), event.text]);
          break;
        case "busy":
          busyVersion += 1;
          setBusy(event.busy ? event.operation ?? "message" : null);
          readSnapshot(sid);
          break;
        case "commits_updated":
          readSnapshot(sid);
          break;
        case "memory_updated":
          onMemoryUpdated?.(event.revision);
          break;
      }
    }, (open) => {
      if (!live) return;
      setConnected(open);
      // The authenticated read distinguishes lost connectivity from an expired launch token.
      readSnapshot(sid);
      if (open) readHistory(sid);
    });
    return () => {
      live = false;
      reload.current = null;
      close();
    };
  }, [sid, onMemoryUpdated]);

  useEffect(() => {
    if (!sid || !connected) return;
    const awaitingDecision = Boolean(snapshot?.chapter_review || snapshot?.approval_prompts.length);
    if (!snapshot?.active_turn_id && !busy && !awaitingDecision) return;
    // A background executor can publish an approval before a chat record is emitted.
    const timer = window.setInterval(refresh, awaitingDecision ? 750 : 1500);
    return () => window.clearInterval(timer);
  }, [sid, connected, busy, snapshot?.active_turn_id, snapshot?.approval_prompts.length,
    snapshot?.chapter_review?.approval_id, refresh]);

  return { records, progress, snapshot, busy, connected, loading, error, refresh };
}
