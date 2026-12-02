import { describe, expect, it } from 'vitest';
import { comparisonFrameKey, createComparisonFrameCache } from '../state/comparisonFrame';
import type { AdjustParams } from '../types/editor';

function params(): AdjustParams {
  return {
    crop: { rect: { x:0,y:0,width:1,height:1 }, aspect:{kind:'free'}, quarterTurns:0, straighten:0, flipH:false, flipV:false },
    rotate:0, zoom:1, profileAmount:100, exposure:0, retouchBlemish:0, retouchTextured:0, retouchNeutralGray:0,
  } as AdjustParams;
}
function deferred<T>() {
  let resolve!: (value:T)=>void;
  let reject!: (reason:unknown)=>void;
  const promise=new Promise<T>((a,b)=>{resolve=a;reject=b});
  return {promise,resolve,reject};
}

describe('cached original frame',()=>{
  it('does not depend on retouch strengths, tone edits or viewport transformations',()=>{
    const a=params();const b={...a,retouchBlemish:100,retouchTextured:70,retouchNeutralGray:80,exposure:2,profileId:3};
    expect(comparisonFrameKey(1,a,2048,null)).toBe(comparisonFrameKey(1,b,2048,null));
    expect(comparisonFrameKey(1,a,2048,null)).toBe(comparisonFrameKey(1,{...a,profileAmount:50},2048,null));
  });
  it('invalidates for loaded photo, crop, recipe geometry, DCP and render extent',()=>{
    const a=params();const key=comparisonFrameKey(1,a,2048,'a.dcp');
    for(const p of [{...a,rotate:10},{...a,zoom:2},{...a,profileAmount:50},{...a,crop:{...a.crop,flipH:true}},{...a,crop:{...a.crop,rect:{...a.crop.rect,x:0.1,width:0.9}}}]){
      expect(comparisonFrameKey(1,p,2048,'a.dcp')).not.toBe(key);
    }
    expect(comparisonFrameKey(2,a,2048,'a.dcp')).not.toBe(key);
    expect(comparisonFrameKey(1,a,1280,'a.dcp')).not.toBe(key);
    expect(comparisonFrameKey(1,a,2048,'b.dcp')).not.toBe(key);
    expect(comparisonFrameKey(1,a,2048,null)).not.toBe(key);
  });
  it('serves repeated comparison toggles synchronously without waiting for a slow effect',async()=>{
    const cache=createComparisonFrameCache<{pixels:number}>();let loads=0;
    const frame={pixels:42};await cache.prepare('source',async()=>{loads++;return frame});
    const slowEffect=deferred<void>();let effectDone=false;void slowEffect.promise.then(()=>{effectDone=true});
    for(let i=0;i<100;i++) expect(cache.peek('source')).toBe(frame);
    expect(loads).toBe(1);expect(effectDone).toBe(false);
    await cache.prepare('source',async()=>{throw new Error('cached original must not render again')});
    slowEffect.resolve();await slowEffect.promise;
  });
  it('coalesces the same initial request',async()=>{
    const cache=createComparisonFrameCache<string>();const load=deferred<string>();let count=0;
    const a=cache.prepare('a',()=>{count++;return load.promise});
    const b=cache.prepare('a',()=>{count++;return load.promise});
    expect(a).toBe(b);expect(count).toBe(1);expect(cache.peek('a')).toBeUndefined();
    load.resolve('original');expect(await a).toBe('original');expect(cache.peek('a')).toBe('original');
  });
  it('cannot publish a late crop or DCP response over a newer key',async()=>{
    const cache=createComparisonFrameCache<string>();const old=deferred<string>();const fresh=deferred<string>();
    const a=cache.prepare('old',()=>old.promise);const b=cache.prepare('new',()=>fresh.promise);
    fresh.resolve('correct');await b;old.resolve('stale');await a;
    expect(cache.peek('new')).toBe('correct');expect(cache.peek('old')).toBeUndefined();
  });
  it('clear cancels publishing even when the next photo reuses the same key',async()=>{
    const cache=createComparisonFrameCache<string>();const old=deferred<string>();
    const a=cache.prepare('same',()=>old.promise);cache.clear();
    await cache.prepare('same',async()=>'new');old.resolve('old');await a;
    expect(cache.peek('same')).toBe('new');
  });
  it('old failures cannot clear a newer pending frame and a failed current key can retry',async()=>{
    const cache=createComparisonFrameCache<string>();const old=deferred<string>();const fresh=deferred<string>();
    const a=cache.prepare('a',()=>old.promise);const b=cache.prepare('b',()=>fresh.promise);
    old.reject(new Error('old failed'));await expect(a).rejects.toThrow('old failed');
    fresh.resolve('fresh');await b;expect(cache.peek('b')).toBe('fresh');
    await expect(cache.prepare('c',async()=>{throw new Error('retry')})).rejects.toThrow('retry');
    await cache.prepare('c',async()=>'ok');expect(cache.peek('c')).toBe('ok');
  });
});
