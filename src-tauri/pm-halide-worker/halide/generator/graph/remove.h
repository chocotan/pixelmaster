// Halide graph extension for the EXISTING worker, not a second renderer.
// Adapted from LightCraft b70ae1741e8236757377ca85eecaafb8788a82ab:
// pipeline/src/{spots,redeye,visualize}.rs. Copyright (c) 2026 ArtCraft Team and
// the LightCraft contributors. MIT; full notice in LightCraft-MIT.txt.
// No JIT or schedule here. Register/schedule these Funcs in the worker's cache AOT
// generator. Input and output are source-relative SCENE-LINEAR RGB.
#pragma once
#include <Halide.h>
#include <vector>

namespace pm_remove {
using namespace Halide;
inline Expr smooth(Expr a, Expr b, Expr x) {
    Expr t = clamp((x-a)/max(b-a, 1e-6f), 0.f, 1.f);
    return t*t*(3.f-2.f*t);
}
inline Expr bilinear(Func src, Expr x, Expr y, Expr c, Expr w, Expr h) {
    // Public coordinates describe pixel centers; Func indices describe samples.
    Expr sx = clamp(x-0.5f, 0.f, cast<float>(w-1));
    Expr sy = clamp(y-0.5f, 0.f, cast<float>(h-1));
    Expr ix = cast<int>(floor(sx)), iy = cast<int>(floor(sy));
    Expr fx = sx-ix, fy = sy-iy;
    return lerp(lerp(src(ix,iy,c),src(min(ix+1,w-1),iy,c),fx),
                lerp(src(ix,min(iy+1,h-1),c),src(min(ix+1,w-1),min(iy+1,h-1),c),fx),fy);
}

// Return one scalar per 48 deterministic candidate offsets. The bridge chooses
// the smallest finite score and stores its normalized offset in the document.
// All pixel reads/scoring are Halide-owned, selection is point geometry only.
inline Func source_scores(Func src, Expr tx, Expr ty, Expr radius, Expr w, Expr h) {
    Var k;
    RDom ring(0,24,0,3);
    Expr r = max(radius,1.f), distance = select(k/16==0,2.4f,k/16==1,3.2f,4.2f)*r;
    Expr angle = cast<float>(k%16)*(6.283185307179586f/16.f);
    Expr dx = cos(angle)*distance, dy = sin(angle)*distance;
    Expr ra = cast<float>(ring.x)*(6.283185307179586f/24.f);
    Expr rr = select(ring.y==0,1.05f,ring.y==1,1.325f,1.6f)*r;
    Expr ox = cos(ra)*rr, oy = sin(ra)*rr;
    Expr valid = tx-r*1.6f>=0.5f && ty-r*1.6f>=0.5f && tx+r*1.6f<w && ty+r*1.6f<h
        && tx+dx-r*1.6f>=0.5f && ty+dy-r*1.6f>=0.5f && tx+dx+r*1.6f<w && ty+dy+r*1.6f<h;
    Expr error = 0.f;
    for (int c=0;c<3;c++) {
        Expr a = sqrt(max(bilinear(src,tx+ox,ty+oy,c,w,h),0.f));
        Expr b = sqrt(max(bilinear(src,tx+dx+ox,ty+dy+oy,c,w,h),0.f));
        error += (a-b)*(a-b);
    }
    Func mean;
    mean(k) = sum(sqrt(max(bilinear(src,tx+ox,ty+oy,1,w,h),0.f)))/72.f;
    Expr inner = select(ring.y==0,0.2f,ring.y==1,0.55f,0.9f)*r;
    Expr si = sqrt(max(bilinear(src,tx+dx+cos(ra)*inner,ty+dy+sin(ra)*inner,1,w,h),0.f));
    Func scores;
    scores(k) = select(valid, sum(error) + sum((si-mean(k))*(si-mean(k)))*0.5f, 1e30f);
    return scores;
}

struct SpotGraph { Func result, coverage; std::vector<Func> stages; };
// points(i,0/1) are full SOURCE pixels. Offset is source pixels. mode: 0
// Remove, 1 Heal, 2 Clone. Automatic offsets must be resolved before evaluation.
inline SpotGraph spot(Func src, Func points, Expr count, Expr radius,
                      Expr feather, Expr opacity, Expr dx, Expr dy,
                      Expr mode, Expr w, Expr h) {
    Var x,y,c;
    RDom p(0,max(count,1));
    Expr r=max(radius,1.f), px=cast<float>(x)+0.5f, py=cast<float>(y)+0.5f;
    Expr distance = sqrt(pow(px-points(p,0),2)+pow(py-points(p,1),2));
    Func nearest;
    nearest(x,y) = minimum(distance);
    Func alpha;
    Expr inner=r*(1.f-clamp(feather,0.f,1.f)*0.8f);
    alpha(x,y)=select(feather<=0.f,select(nearest(x,y)<r,1.f,0.f),1.f-smooth(inner,r,nearest(x,y)))*clamp(opacity,0.f,1.f);
    Func sampled, diff;
    sampled(x,y,c)=bilinear(src,px+dx,py+dy,c,w,h);
    // Boundary repeat is explicit so ROI and whole-frame calls read identical data.
    Expr xx=clamp(x,0,w-1), yy=clamp(y,0,h-1);
    Expr outside=select(alpha(xx,yy)<0.02f,1.f,0.f);
    diff(x,y,c)=select(c==3,outside,(src(xx,yy,min(c,2))-sampled(xx,yy,min(c,2)))*outside);
    Expr sigma=max(r*0.6f,1.f), support=cast<int>(ceil(sigma*3.f));
    RDom g(-support,2*support+1);
    Expr weight=exp(-cast<float>(g*g)/(2.f*sigma*sigma));
    Func bx, by;
    bx(x,y,c)=sum(diff(x+g,y,c)*weight);
    by(x,y,c)=sum(bx(x,y+g,c)*weight);
    Func result;
    Expr correction=by(x,y,c)/max(by(x,y,3),1e-4f);
    Expr repaired=sampled(x,y,c)+select(mode==2,0.f,correction);
    result(x,y,c)=select(alpha(x,y)<=0.f,src(x,y,c),max(lerp(src(x,y,c),repaired,alpha(x,y)),0.f));
    return {result,alpha,{nearest,alpha,sampled,diff,bx,by}};
}

// Red-eye pupil detection on a 40x40 grid. Tuple = center x/y, radius,
// found (0/1), in SOURCE pixels. rx/ry are the drawn search ellipse radii.
inline Func pupil(Func src, Expr cx, Expr cy, Expr rx, Expr ry, Expr pet, Expr w, Expr h) {
    pet = pet != 0;
    RDom g(0,40,0,40);
    Expr dx=(cast<float>(g.x)+0.5f)/20.f-1.f, dy=(cast<float>(g.y)+0.5f)/20.f-1.f;
    Expr x=cx+dx*rx, y=cy+dy*ry;
    Expr valid=dx*dx+dy*dy<=1.f && x>=0.f && y>=0.f && x<w && y<h;
    Expr ix=clamp(cast<int>(x),0,w-1), iy=clamp(cast<int>(y),0,h-1);
    Expr red=src(ix,iy,0), green=src(ix,iy,1), blue=src(ix,iy,2);
    Expr lum=red*0.2126f+green*0.7152f+blue*0.0722f;
    Func stats;
    stats()=Tuple(sum(select(valid,lum,0.f)),sum(select(valid,1.f,0.f)),maximum(select(valid,lum,0.f)));
    Expr ymax=max(stats()[2],1e-6f), mean=stats()[0]/max(stats()[1],1.f);
    Expr red_weight=select(red>1e-3f,smooth(0.22f,0.42f,(red-max(green,blue))/(red+green+blue+1e-6f)),0.f);
    Expr pet_weight=select(ymax>=mean*1.5f,smooth(0.5f,0.8f,lum/ymax),0.f);
    Expr weight=select(valid,select(pet,pet_weight,red_weight),0.f);
    Func total;
    total()=Tuple(sum(weight),sum(x*weight),sum(y*weight));
    Expr found=total()[0]>=3.f;
    Func out;
    out()=Tuple(select(found,total()[1]/max(total()[0],1e-6f),cx),
                select(found,total()[2]/max(total()[0],1e-6f),cy),
                select(found,sqrt(total()[0]/max(stats()[1],1.f)*rx*ry),min(rx,ry)*0.5f),cast<int>(found));
    return out;
}

inline SpotGraph eye(Func src, Func detected, Expr pupil_size, Expr darken, Expr pet,
                    Expr catchlight, Expr light_x, Expr light_y) {
    pet = pet != 0;
    catchlight = catchlight != 0;
    Var x,y,c;
    Expr cx=detected()[0],cy=detected()[1],r=max(detected()[2]*(0.5f+clamp(pupil_size,0.f,1.f)),0.5f);
    Expr distance=sqrt(pow(cast<float>(x)+0.5f-cx,2)+pow(cast<float>(y)+0.5f-cy,2))/r;
    Expr m=select(pet,1.f-smooth(0.95f,1.2f,distance),1.f-smooth(1.f,1.35f,distance));
    Expr red=src(x,y,0), green=src(x,y,1), blue=src(x,y,2);
    Expr a=m*select(pet,1.f,smooth(0.25f,0.5f,(red-max(green,blue))/max(red,1e-6f)));
    Expr neutral=select(pet,min(0.2126f*red+0.7152f*green+0.0722f*blue,0.04f)*(1.f-0.85f*darken),
                        0.5f*(green+blue)*(1.f-0.9f*darken));
    Expr ld=sqrt(pow(cast<float>(x)+0.5f-cx-light_x*r,2)+pow(cast<float>(y)+0.5f-cy-light_y*r,2))/max(r*0.22f,0.5f);
    Expr lm=select(pet && catchlight,1.f-smooth(0.5f,1.f,ld),0.f);
    Func result,coverage;
    coverage(x,y)=max(a,lm);
    result(x,y,c)=select(coverage(x,y)<=0.f,src(x,y,c),lerp(lerp(src(x,y,c),neutral,a),0.9f,lm));
    return {result,coverage};
}

// Diagnostic only, on normalized encoded display RGB AFTER tone/color. Never
// publish into Inpaint. Upstream high-pass sigma is .006 of the long edge;
// threshold is the public 0..100 sensitivity slider (100 detects faint spots).
inline Func visualize(Func src, Expr threshold, Expr w, Expr h, std::vector<Func> *stages=nullptr) {
    Var x,y,c;
    Func l,bx,by;
    Expr xx=clamp(x,0,w-1), yy=clamp(y,0,h-1);
    l(x,y)=0.2126f*src(xx,yy,0)+0.7152f*src(xx,yy,1)+0.0722f*src(xx,yy,2);
    Expr sigma=max(cast<float>(max(w,h))*0.006f,0.8f),support=cast<int>(ceil(3.f*sigma));
    RDom g(-support,2*support+1);
    Expr weight=exp(-cast<float>(g*g)/(2.f*sigma*sigma));
    Expr norm=sum(weight);
    bx(x,y)=sum(l(x+g,y)*weight)/norm;
    by(x,y)=sum(bx(x,y+g)*weight)/norm;
    Expr sensitivity=1.f-clamp(cast<float>(threshold),0.f,100.f)/100.f;
    Expr thr=0.01f+0.2f*sensitivity*sensitivity;
    Func out;
    out(x,y,c)=select(abs(l(x,y)-by(x,y))>thr,1.f,0.f);
    if (stages) *stages={l,bx,by};
    return out;
}
// Pack once AFTER replaying the ordered graph. Alpha is binary repair coverage:
// feather/opacity were already blended in linear light. Flatten overlapping ROIs
// into disjoint tiles before set_inpaint_patches (existing atlas is later-wins).
inline Func patch(Func result, Func union_coverage) {
    Var x,y,c;
    Expr v=clamp(result(x,y,min(c,2)),0.f,1.f);
    Expr s=select(v<=0.0031308f,v*12.92f,1.055f*pow(v,1.f/2.4f)-0.055f);
    Func out;
    out(x,y,c)=cast<uint8_t>(select(c==3,select(union_coverage(x,y)>0.f,255.f,0.f),round(s*255.f)));
    return out;
}

struct DustGraph { Func candidates; std::vector<Func> stages; };
// Adapted from pipeline/src/dust.rs at the same pinned MIT commit. Pixel work
// stays here; connected-component point geometry is grouped by dust_spots().
// Input is normalized encoded RGB on a bounded <=1024x1024 analysis proxy.
inline DustGraph dust(Func src, Expr sensitivity, Expr w, Expr h) {
    Var x,y,c;
    Func l,ax,around,detail,tx,texture;
    Expr xx=clamp(x,0,w-1), yy=clamp(y,0,h-1);
    l(x,y)=0.2126f*src(xx,yy,0)+0.7152f*src(xx,yy,1)+0.0722f*src(xx,yy,2);
    Expr sigma=max(0.012f*cast<float>(max(w,h)),2.f);
    Expr support=cast<int>(ceil(sigma*3.f));
    RDom g(-support,2*support+1);
    Expr wt=exp(-cast<float>(g*g)/(2.f*sigma*sigma)),norm=sum(wt);
    ax(x,y)=sum(l(x+g,y)*wt)/norm;
    around(x,y)=sum(ax(x,y+g)*wt)/norm;
    detail(x,y)=abs(l(x,y)-around(x,y));
    Expr ts=max(0.02f*cast<float>(max(w,h)),3.f),span=cast<int>(ceil(ts*3.f));
    RDom q(-span,2*span+1);
    Expr tw=exp(-cast<float>(q*q)/(2.f*ts*ts)),tn=sum(tw);
    tx(x,y)=sum(detail(x+q,y)*tw)/tn;
    texture(x,y)=sum(tx(x,y+q)*tw)/tn;
    Expr dark=max(around(x,y)-l(x,y),0.f);
    Expr min_dark=0.03f-0.022f*clamp(cast<float>(sensitivity)/100.f,0.f,1.f);
    Func candidate;
    candidate(x,y,c)=select(c==0,select(dark>min_dark && dark>3.f*texture(x,y) && l(x,y)>0.08f,1.f,0.f),dark);
    return {candidate,{l,ax,around,detail,tx,texture}};
}
}
