fn unit(v:f32)->f32 {if v.is_finite() {v.clamp(0.,1.)} else {0.}}
pub(super) fn encode(v:f32)->f32 {let x=unit(v);if x<=0.0031308 {x*12.92} else {1.055*x.powf(1./2.4)-0.055}}
pub(super) fn decode(v:f32)->f32 {let x=unit(v);if x<=0.04045 {x/12.92} else {((x+0.055)/1.055).powf(2.4)}}
pub(super) fn lab(rgb:[f32;3])->[f32;3] {
    let [r,g,b]=rgb.map(unit);
    let xn=(0.412453*r+0.357580*g+0.180423*b)*(1.0f32/0.950456);
    let yn=0.212671*r+0.715160*g+0.072169*b;
    let zn=(0.019334*r+0.119193*g+0.950227*b)*(1.0f32/1.088754);
    let f=|v:f32| {let t=v.max(0.);if t>0.008856 {t.cbrt()} else {7.787*t+16.0f32/116.}};
    let (x,y,z)=(f(xn),f(yn),f(zn));[116.*y-16.,500.*(x-y),200.*(y-z)]
}
