import { describe, expect, it } from 'vitest';
import { resolveThemeMode } from '../state/theme';

describe('theme resolution', () => {
  it('resolves explicit dark and light modes regardless of system preference', () => {
    expect(resolveThemeMode('dark', true)).toBe('dark');
    expect(resolveThemeMode('dark', false)).toBe('dark');
    expect(resolveThemeMode('light', true)).toBe('light');
    expect(resolveThemeMode('light', false)).toBe('light');
  });

  it('follows system preference when mode is system', () => {
    expect(resolveThemeMode('system', true)).toBe('light');
    expect(resolveThemeMode('system', false)).toBe('dark');
  });
});
