import { useEffect, useState } from "react";

interface Resource<T> {
  data: T | null;
  loading: boolean;
  error: string;
}

export function useMemoryResource<T>(load: (() => Promise<T>) | null, revision: string): Resource<T> {
  const [state, setState] = useState<Resource<T> & { load: typeof load }>({
    load: null, loading: false, data: null, error: "",
  });

  useEffect(() => {
    if (!load) return;
    let current = true;
    setState((previous) => ({
      load, loading: true, data: previous.load === load ? previous.data : null, error: "",
    }));
    void load().then(
      (data) => current && setState({ load, loading: false, data, error: "" }),
      (error: Error) => current && setState({ load, loading: false, data: null, error: error.message }),
    );
    return () => { current = false; };
  }, [load, revision]);

  return load && state.load === load ? state : { data: null, loading: Boolean(load), error: "" };
}
