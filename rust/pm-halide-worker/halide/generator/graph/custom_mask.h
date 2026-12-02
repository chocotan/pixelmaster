#pragma once
#include "Halide.h"
namespace pm_custom_mask {
using namespace Halide;
inline Expr smooth(Expr t) {t=clamp(t,0.0f,1.0f);return t*t*(3.0f-2.0f*t);}
// Ordered component reduction over source-coordinate geometry; no host pixels.
inline Func raster(Func source,Func local_masks,Func records,Expr count,Expr source_width,Expr source_height,
                   Expr mask_width,Expr mask_height,
                   Expr width,Expr height,Expr visible,Expr invert,Expr amount) {
    Var x,y,c;
    Expr sx=(cast<float>(x)+0.5f)*source_width/width,sy=(cast<float>(y)+0.5f)*source_height/height;
    Expr ix=clamp(cast<int>(floor(sx)),0,source_width-1),iy=clamp(cast<int>(floor(sy)),0,source_height-1);
    Func rgb;rgb(x,y,c)=clamp(source(ix,iy,c),0.0f,65504.0f);
    Expr luma=rgb(x,y,0)*0.2126f+rgb(x,y,1)*0.7152f+rgb(x,y,2)*0.0722f;
    RDom r(0,count);
    Expr kind=cast<int>(records(0,r)),op=cast<int>(records(1,r)),end=records(2,r)!=0.0f;
    Expr ax=records(3,r)*source_width,ay=records(4,r)*source_height;
    Expr bx=records(5,r)*source_width,by=records(6,r)*source_height;
    Expr feather=records(8,r),density=records(9,r),vx=bx-ax,vy=by-ay;
    Expr t=clamp(((sx-ax)*vx+(sy-ay)*vy)/max(vx*vx+vy*vy,1e-12f),0.0f,1.0f);
    Expr px=sx-ax-t*vx,py=sy-ay-t*vy;
    Expr radius=max(records(7,r)*min(source_width,source_height),0.5f),distance=sqrt(px*px+py*py)/radius;
    Expr brush=select(feather==0.0f,select(distance<=1.0f,1.0f,0.0f),1.0f-smooth((distance-(1.0f-feather))/max(feather,1e-12f)));
    Expr projection=((sx-ax)*vx+(sy-ay)*vy)/max(vx*vx+vy*vy,1e-12f);
    Expr linear=select(feather==0.0f,select(projection>=0.5f,1.0f,0.0f),smooth((projection-(0.5f-feather*0.5f))/max(feather,1e-12f)));
    Expr rx=(sx-ax)/max(records(5,r)*source_width,0.5f),ry=(sy-ay)/max(records(6,r)*source_height,0.5f),rd=sqrt(rx*rx+ry*ry);
    Expr radial=select(feather==0.0f,select(rd<=1.0f,1.0f,0.0f),1.0f-smooth((rd-(1.0f-feather))/max(feather,1e-12f)));
    Expr lum_distance=max(records(3,r)-luma,luma-records(4,r));
    Expr luminance=select(feather==0.0f,select(lum_distance<=0.0f,1.0f,0.0f),1.0f-smooth(lum_distance/max(feather,1e-12f)));
    Expr dr=rgb(x,y,0)-records(3,r),dg=rgb(x,y,1)-records(4,r),db=rgb(x,y,2)-records(5,r);
    Expr color_distance=sqrt((dr*dr+dg*dg+db*db)/3.0f)-records(7,r);
    Expr color=select(feather==0.0f,select(color_distance<=0.0f,1.0f,0.0f),1.0f-smooth(color_distance/max(feather,1e-12f)));
    Expr mx=sx*mask_width/source_width-0.5f,my=sy*mask_height/source_height-0.5f;
    Expr x0=cast<int>(floor(mx)),y0=cast<int>(floor(my)),tx=mx-floor(mx),ty=my-floor(my);
    auto sample=[&](Expr channel) {
        Expr top=lerp(cast<float>(local_masks(x0,y0,channel)),cast<float>(local_masks(x0+1,y0,channel)),tx);
        Expr bottom=lerp(cast<float>(local_masks(x0,y0+1,channel)),cast<float>(local_masks(x0+1,y0+1,channel)),tx);
        return clamp(lerp(top,bottom,ty)/255.0f,0.0f,1.0f);
    };
    Expr mask_id=cast<int>(clamp(records(3,r),0.0f,5.0f));
    Expr semantic=cast<int>(clamp(records(4,r),0.0f,16.0f));
    // Same 17-channel person blocks and background rule as tone_color.cpp.
    Expr semantic_coverage=select(mask_id==1,select(semantic==0,sample(11),0.0f),mask_id==0,
        max(sample(semantic),max(sample(17+semantic),max(sample(34+semantic),sample(51+semantic)))),
        sample(clamp(mask_id-2,0,3)*17+semantic));
    Expr primitive=clamp(select(kind==0,brush,kind==1,linear,kind==2,radial,kind==3,luminance,
        kind==5,semantic_coverage,color)*density,0.0f,1.0f);
    Func state;state(x,y)=Tuple(0.0f,0.0f);
    Expr component=max(state(x,y)[1],primitive),previous=state(x,y)[0];
    Expr combined=select(kind==6,1.0f-previous,op==0,max(previous,component),op==1,previous*(1.0f-component),previous*component);
    state(x,y)=Tuple(select(end,combined,previous),select(end,0.0f,component));
    Func mask;Expr coverage=select(invert!=0,1.0f-state(x,y)[0],state(x,y)[0]);
    mask(x,y)=cast<uint8_t>(clamp(coverage*amount*cast<float>(visible),0.0f,1.0f)*255.0f+0.5f);
    return mask;
}
inline Func overlay(Func bank,Expr slot,Func transform,Expr width,Expr height) {
    Var x,y,c;
    Expr sx=transform(0)*(cast<float>(x)+0.5f)+transform(1)*(cast<float>(y)+0.5f)+transform(2)-0.5f;
    Expr sy=transform(3)*(cast<float>(x)+0.5f)+transform(4)*(cast<float>(y)+0.5f)+transform(5)-0.5f;
    Expr ix=clamp(cast<int>(floor(sx)),0,width-1),iy=clamp(cast<int>(floor(sy)),0,height-1);
    Expr fx=sx-floor(sx),fy=sy-floor(sy);
    Expr alpha=lerp(lerp(cast<float>(bank(ix,iy,slot)),cast<float>(bank(min(ix+1,width-1),iy,slot)),fx),
        lerp(cast<float>(bank(ix,min(iy+1,height-1),slot)),cast<float>(bank(min(ix+1,width-1),min(iy+1,height-1),slot)),fx),fy);
    Func result;result(x,y,c)=cast<uint8_t>(select(c==0,255.0f,c==3,round(alpha),0.0f));return result;
}
}
