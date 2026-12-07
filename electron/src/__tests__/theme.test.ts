import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { resolveThemeMode } from '../state/theme';

const srcDir = path.resolve(__dirname, '..');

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

  it('defines light-mode curve & wheel tokens without broken modal backdrop descendant rules', () => {
    const lightCss = fs.readFileSync(path.join(srcDir, 'styles/lightTheme.css'), 'utf8');
    expect(lightCss).toContain('--pm-curve-bg-0:');
    expect(lightCss).toContain('--pm-curve-bg-1:');
    expect(lightCss).toContain('--pm-curve-bg-2:');
    expect(lightCss).toContain('--pm-curve-zone:');
    expect(lightCss).toContain('--pm-wheel-core:');
    expect(lightCss).toContain('.text-\\[\\#E06C6A\\]');
    expect(lightCss).toContain('.text-\\[\\#7BC48B\\]');
    expect(lightCss).toContain('.text-\\[\\#74A2DE\\]');
    // Regression guard: never re-introduce descendant rule that breaks bg-black/70 modals!
    const strippedCss = lightCss.replace(/\/\*[\s\S]*?\*\//g, '');
    expect(strippedCss).not.toMatch(/\[class\*=['"]bg-black['"]\]\s+\.text-white\b/);
  });

  it('uses theme CSS variables in CurveEditor, ColorWheel, and BottomFilmstrip', () => {
    const curveSrc = fs.readFileSync(path.join(srcDir, 'components/CurveEditor.tsx'), 'utf8');
    expect(curveSrc).toContain('var(--pm-curve-bg-0)');
    expect(curveSrc).toContain('var(--pm-curve-zone)');
    expect(curveSrc).not.toContain('stopColor="#19191C"');

    const wheelSrc = fs.readFileSync(path.join(srcDir, 'components/ColorWheel.tsx'), 'utf8');
    expect(wheelSrc).toContain('var(--pm-wheel-core)');
    expect(wheelSrc).not.toContain('#1A1A1C');

    const stripSrc = fs.readFileSync(path.join(srcDir, 'components/BottomFilmstrip.tsx'), 'utf8');
    expect(stripSrc).toContain('var(--pm-gold)');
    expect(stripSrc).toContain('var(--pm-success)');
    expect(stripSrc).toContain('pm-keep-white');
  });
});
