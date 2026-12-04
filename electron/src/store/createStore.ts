import { useSyncExternalStore } from 'react';

export type SetStateAction<T> = T | ((prev: T) => T);
export type StateSetter<T> = (action: SetStateAction<T>) => void;

export interface Store<S> {
  getState: () => S;
  setState: (partial: Partial<S> | ((prev: S) => Partial<S>)) => void;
  subscribe: (listener: () => void) => () => void;
  reset: () => void;
}

/**
 * Lightweight zero-dependency external store built on React 19 `useSyncExternalStore`.
 * Allows React components to subscribe to fine-grained slices without prop-drilling,
 * while async hooks read fresh state via `getState()` without manual ref mirroring.
 */
export function createStore<S extends object>(createInitial: () => S): Store<S> {
  let state = createInitial();
  const listeners = new Set<() => void>();

  const getState = () => state;

  const setState: Store<S>['setState'] = (partial) => {
    const patch = typeof partial === 'function' ? partial(state) : partial;
    let changed = false;
    for (const key of Object.keys(patch) as Array<keyof S>) {
      if (!Object.is(state[key], patch[key])) {
        changed = true;
        break;
      }
    }
    if (!changed) return;
    state = { ...state, ...patch };
    for (const listener of listeners) {
      listener();
    }
  };

  const subscribe = (listener: () => void) => {
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  };

  const reset = () => {
    state = createInitial();
    for (const listener of listeners) {
      listener();
    }
  };

  return { getState, setState, subscribe, reset };
}

export function useStoreSelector<S extends object, T>(
  store: Store<S>,
  selector: (state: S) => T,
): T {
  return useSyncExternalStore(
    store.subscribe,
    () => selector(store.getState()),
    () => selector(store.getState()),
  );
}

/**
 * Helper to create React-`Dispatch<SetStateAction<T>>`-compatible field setters
 * backed directly by an external `Store<S>` (zero boilerplate during incremental migration).
 */
export function makeFieldSetter<S extends object, K extends keyof S>(
  store: Store<S>,
  key: K,
): StateSetter<S[K]> {
  return (action) => {
    store.setState((prev) => ({
      [key]: typeof action === 'function' ? (action as (p: S[K]) => S[K])(prev[key]) : action,
    } as unknown as Partial<S>));
  };
}
