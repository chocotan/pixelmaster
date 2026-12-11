import { describe, expect, it, vi } from 'vitest';
import { renderVersion, sameRenderVersion } from '../../electron-src/renderProtocol';
import { createNativeRenderScheduler, nativeRequestPolicy } from '../../electron-src/renderScheduler';
const flush=async () => {for(let i=0;i<12;i++)await Promise.resolve();};
describe('native Session priority scheduler', () => {
  it('rejects out-of-order results from a photo, recipe or geometry revision', () => {
    const current={photoEpoch:3,recipeRevision:17,geometryRevision:4};
    expect(sameRenderVersion(current,{...current})).toBe(true);
    for(const field of ['photoEpoch','recipeRevision','geometryRevision'] as const)expect(sameRenderVersion(current,{...current,[field]:current[field]-1})).toBe(false);
  });
  it('validates all optional request identities before native dispatch', () => {
    expect(renderVersion({traceId:8,photoEpoch:2,recipeRevision:9,geometryRevision:3})).toEqual({traceId:8,photoEpoch:2,recipeRevision:9,geometryRevision:3});
    expect(renderVersion({})).toEqual({});
    for(const value of [NaN,Infinity,-1,1.5,Number.MAX_SAFE_INTEGER+1])expect(()=>renderVersion({recipeRevision:value})).toThrow('invalid render');
  });
  it('preempts background tiles, preserves warmups, and prioritizes the latest interactive recipe', async () => {
    const cancel=vi.fn();const queue=createNativeRenderScheduler(cancel);
    let done!:()=>void;const calls:string[]=[];
    const tile=queue.submit({priority:40,preemptible:true},()=>new Promise<void>((resolve)=>{done=resolve;}));
    const warm=queue.submit({key:'warm',priority:20},async()=>{calls.push('warm');});
    const stale=queue.submit({key:'draft',priority:0},async()=>{calls.push('stale');}).catch(String);
    const latest=queue.submit({key:'draft',priority:0},async()=>{calls.push('latest');});
    expect(cancel).toHaveBeenCalledOnce();done();await flush();
    await Promise.all([tile,warm,latest]);expect(await stale).toContain('cancelled');
    expect(calls).toEqual(['latest','warm']);
  });
  it('invalidates old queued warmups before opening the next photo', async () => {
    const cancel=vi.fn();const queue=createNativeRenderScheduler(cancel);let done!:()=>void;
    const active=queue.submit({priority:20},()=>new Promise<void>((resolve)=>{done=resolve;}));
    const stale=queue.submit({key:'warm',priority:20},async()=>99).catch(String);
    queue.invalidate();const open=queue.submit({priority:-10},async()=>42);
    expect(cancel).toHaveBeenCalledOnce();expect(await stale).toContain('photo epoch changed');
    done();await active;expect(await open).toBe(42);
  });
  it('does not let a late endpoint request cancel the exact settled consumer',async()=>{
    const cancel=vi.fn();const queue=createNativeRenderScheduler(cancel);let done!:()=>void;
    const settled=queue.submit({key:'settled',priority:30,preemptible:true},()=>new Promise<void>(resolve=>{done=resolve;}));
    const endpoint=queue.submit({key:'blend:field',priority:20},async()=>42);
    expect(cancel).not.toHaveBeenCalled();done();await settled;expect(await endpoint).toBe(42);
  });
  it('never cancels an already running endpoint warmup', async () => {
    const cancel=vi.fn();const queue=createNativeRenderScheduler(cancel);let done!:()=>void;
    const warm=queue.submit({priority:20},()=>new Promise<void>((resolve)=>{done=resolve;}));
    const input=queue.submit({priority:0},async()=>42);
    expect(cancel).not.toHaveBeenCalled();done();await warm;expect(await input).toBe(42);
  });
  it('routes before, draft, warm, settled, tiles and analysis by actual method capability', () => {
    expect(nativeRequestPolicy('renderPreview',['p',null,null,1024,1024,false,true,true]).priority).toBe(20);
    expect(nativeRequestPolicy('renderPreview',['p',null,null,1024,1024,false,true]).priority).toBe(0);
    expect(nativeRequestPolicy('renderPreview',['p',null,null,2560,2560,true,false]).priority).toBe(70);
    expect(nativeRequestPolicy('renderRegion',['p',null,null,0,0,1024,1024,false,false]).preemptible).toBe(true);
    expect(nativeRequestPolicy('analyzeCurrentPhoto',[]).priority).toBe(60);
    expect(nativeRequestPolicy('prewarmStartupModels', []).priority).toBeGreaterThanOrEqual(80);
    expect(nativeRequestPolicy('trimIdleResources', [true]).priority).toBeGreaterThanOrEqual(80);
    expect(nativeRequestPolicy('scheduleRawWindow', [[], 0]).priority).toBeGreaterThanOrEqual(80);
    expect(nativeRequestPolicy('getLocalOverlay', [0, 0]).priority).toBeGreaterThan(25);
  });
});
