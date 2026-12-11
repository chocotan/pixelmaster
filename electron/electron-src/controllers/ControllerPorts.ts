import type { appLogger, traceOp } from '../appLogger';
import type { NativeAddon } from '../nativeBridge';

export type NativeBridge = InstanceType<NativeAddon['PixelMasterBridge']>;
export type WithBridgeReset<Bridge> = <T>(run: (bridge: Bridge) => T) => T;
export type TraceOperation = typeof traceOp;
export type ControllerLogger = Pick<typeof appLogger, 'info' | 'warn'>;
