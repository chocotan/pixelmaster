import type { appLogger, traceOp } from '../appLogger';
import type { ScheduledNativeBridge } from '../nativeBridge';

export type NativeBridge = ScheduledNativeBridge;
export type WithBridgeReset<Bridge> = <T>(run: (bridge: Bridge) => T) => T;
export type TraceOperation = typeof traceOp;
export type ControllerLogger = Pick<typeof appLogger, 'info' | 'warn'>;
