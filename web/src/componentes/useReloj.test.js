import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import useReloj from './useReloj.js';

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(1_000_000);
});

afterEach(() => {
  vi.useRealTimers();
});

describe('useReloj', () => {
  it('activo, avanza cada intervalo', () => {
    const { result } = renderHook(() => useReloj(true));
    expect(result.current).toBe(1000);
    act(() => vi.advanceTimersByTime(2500));
    expect(result.current).toBe(1002);
  });

  it('inactivo no avanza; al activarse da la hora sin esperar al primer intervalo', () => {
    const { result, rerender } = renderHook(({ activo }) => useReloj(activo), { initialProps: { activo: false } });
    act(() => vi.advanceTimersByTime(60_000));
    expect(result.current).toBe(1000);
    rerender({ activo: true });
    expect(result.current).toBe(1060);
    rerender({ activo: false });
    act(() => vi.advanceTimersByTime(5000));
    expect(result.current).toBe(1060);
  });
});
