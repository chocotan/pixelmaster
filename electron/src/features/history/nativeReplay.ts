import { buildLiquifyImportCommand, buildRepairImportCommand } from '../../../shared/toolCommands';
import { nativeClient, type LiquifyCommand, type RepairCommand } from '../../services/nativeClient';
import { planManualHistoryReplay, type EditorHistoryState, type ManualState } from '../../state/history';
import { serializeCustomMaskDocumentForCrop } from '../../state/customMasks';
import { editorActions } from '../../store/editorStore';
import type { PhotoEditSnapshot } from './photoEditSnapshot';

export interface NativeMutationTracker {
  profileChanged: boolean;
  masksChanged: boolean;
  liquifyChanged: boolean;
  repairChanged: boolean;
}

export function createMutationTracker(): NativeMutationTracker {
  return {
    profileChanged: false,
    masksChanged: false,
    liquifyChanged: false,
    repairChanged: false,
  };
}

export function clearDcpTimer(timer: React.MutableRefObject<number | null>) {
  if (timer.current !== null) window.clearTimeout(timer.current);
  timer.current = null;
}

export async function restoreNativeEdit(
  before: PhotoEditSnapshot,
  after: PhotoEditSnapshot,
  committed: PhotoEditSnapshot,
  isCurrent: () => boolean,
  tracker?: NativeMutationTracker,
) {
  const path = after.dcpProfilePath;
  const profileChanged = [before, committed].some((edit) => edit.dcpProfilePath !== path ||
    (path !== null && edit.params.profileAmount !== after.params.profileAmount));
  if (profileChanged) {
    await window.pixelmaster.setDcpProfile(path, path ? after.params.profileAmount ?? 100 : 100);
    if (tracker) tracker.profileChanged = true;
    if (!isCurrent()) return;
  }
  const masksChanged = JSON.stringify(before.customMasks.document) !== JSON.stringify(after.customMasks.document) ||
    JSON.stringify(before.params.crop) !== JSON.stringify(after.params.crop);
  if (masksChanged) {
    const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(after.customMasks.document, after.params.crop);
    await window.pixelmaster.applyCustomMasks(docJson, cropJson);
    if (tracker) tracker.masksChanged = true;
  }
  return { profileChanged, masksChanged };
}

/**
 * Replay manual tool changes between `cursor` and `target`.
 * - Passes the final target step's crop whenever importing liquify state.
 * - Verifies `applied === true` for native undo/redo so empty stacks can never advance UI history.
 * - Verifies `exportState` explicitly returned a `state` key before accepting.
 */
export async function replayManualHistory(
  { steps, cursor }: EditorHistoryState,
  target: number,
  isCurrent: () => boolean,
  tracker?: NativeMutationTracker,
): Promise<Partial<ManualState>> {
  const plans = planManualHistoryReplay(steps, cursor, target);
  if (!plans.length) return {};
  const targetCrop = steps[target]?.params.crop;
  const patch: Partial<ManualState> = {};

  for (const plan of plans) {
    const commands: Array<LiquifyCommand | RepairCommand> = [];
    if (plan.replacement !== undefined) {
      commands.push(
        plan.kind === 'liquify'
          ? buildLiquifyImportCommand(plan.replacement, targetCrop)
          : buildRepairImportCommand(plan.replacement),
      );
    }
    for (let i = 0; i < Math.abs(plan.delta); i++) {
      commands.push({ action: plan.delta > 0 ? 'redo' : 'undo' });
    }
    for (const command of commands) {
      if (plan.kind === 'repair') {
        const status = await nativeClient.repair(command as RepairCommand);
        if (!isCurrent()) return {};
        if (command.action === 'undo' || command.action === 'redo') {
          if (status.applied !== true) {
            throw new Error(`修复原生${command.action === 'undo' ? '撤销' : '重做'}未执行，状态可能已超出原生栈`);
          }
        }
        if (tracker) tracker.repairChanged = true;
        editorActions.setRepairStatus(status);
      } else {
        const status = await nativeClient.liquify(command as LiquifyCommand);
        if (!isCurrent()) return {};
        if (command.action === 'undo' || command.action === 'redo') {
          if (status.applied !== true) {
            throw new Error(`液化原生${command.action === 'undo' ? '撤销' : '重做'}未执行，状态可能已超出原生栈`);
          }
        }
        if (tracker) tracker.liquifyChanged = true;
        editorActions.setLiquifyStatus(status);
      }
    }
    if (plan.delta !== 0) {
      const exported = await nativeClient[plan.kind]({ action: 'exportState' });
      if (!isCurrent()) return {};
      if (exported.state === undefined) {
        throw new Error(`${plan.kind === 'liquify' ? '液化' : '修复'}状态导出缺少 state 字段`);
      }
      patch[plan.field] = exported.state;
    } else {
      patch[plan.field] = plan.replacement;
    }
  }
  return patch;
}

/**
 * Roll back any native mutations applied before a failed history transition,
 * restoring DCP, custom masks, liquify (with previous crop), and repair state.
 */
export async function rollbackNativeEdit(
  previousEdit: PhotoEditSnapshot,
  previousManual: ManualState,
  tracker: NativeMutationTracker,
  isCurrent: () => boolean,
): Promise<void> {
  if (tracker.profileChanged) {
    await window.pixelmaster.setDcpProfile(
      previousEdit.dcpProfilePath,
      previousEdit.dcpProfilePath ? previousEdit.params.profileAmount ?? 100 : 100,
    );
    if (!isCurrent()) return;
  }
  if (tracker.masksChanged) {
    const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(
      previousEdit.customMasks.document,
      previousEdit.params.crop,
    );
    await window.pixelmaster.applyCustomMasks(docJson, cropJson);
    if (!isCurrent()) return;
  }
  if (tracker.liquifyChanged) {
    const status = await nativeClient.liquify(
      buildLiquifyImportCommand(previousManual.manualLiquify, previousEdit.params.crop),
    );
    if (!isCurrent()) return;
    editorActions.setLiquifyStatus(status);
  }
  if (tracker.repairChanged) {
    const status = await nativeClient.repair(
      buildRepairImportCommand(previousManual.manualRepair),
    );
    if (!isCurrent()) return;
    editorActions.setRepairStatus(status);
  }
}
