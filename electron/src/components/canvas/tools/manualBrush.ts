import type { EditorUiState } from '../../../state/editorUiState';

type LiquifyMode = EditorUiState['liquifyTool'];
const inverse: Partial<Record<LiquifyMode, LiquifyMode>> = {
  bloat: 'pucker', pucker: 'bloat', freeze: 'thaw', thaw: 'freeze',
};

export function liquifyMode(tool: LiquifyMode, alt: boolean) {
  return {
    mode: alt ? inverse[tool] ?? tool : tool,
    direction: alt && (tool === 'twirl' || tool === 'pushLeft') ? -1 : 1,
  };
}

export function repairFeather(density: number) {
  return Math.max(0.05, 1 - density / 100);
}
