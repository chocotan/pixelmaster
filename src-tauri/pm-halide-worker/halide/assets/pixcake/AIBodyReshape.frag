#ifdef GL_ES//for discriminate GLES & GL
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
#else
#define highp
#define mediump
#define lowp
#endif

varying vec2 v_texcoord_out;
uniform sampler2D s_src_texture;
uniform sampler2D s_lut_texture;
#ifndef ENABLE_FLOAT_TEXTURE
uniform float u_ratio;
#endif
uniform float u_shiftImageWidth;
uniform float u_shiftImageHeight;

#if defined(DEF_CATMULL_ROM)
uniform float u_Width;
uniform float u_Height;
vec4 SampleTextureCatmullRom(sampler2D tex, vec2 uv, vec2 texSize)
{
	vec2 samplePos = uv * texSize;
	vec2 texPos1 = floor(samplePos - 0.5) + 0.5;

	vec2 f = samplePos - texPos1;

	vec2 w0 = f * ( -0.5 + f * (1.0 - 0.5*f));
	vec2 w1 = 1.0 + f * f * (-2.5 + 1.5*f);
	vec2 w2 = f * ( 0.5 + f * (2.0 - 1.5*f) );
	vec2 w3 = f * f * (-0.5 + 0.5 * f);

	vec2 w12 = w1 + w2;
	vec2 offset12 = w2 / (w1 + w2);

	vec2 texPos0 = texPos1 - vec2(1.0);
	vec2 texPos3 = texPos1 + vec2(2.0);
	vec2 texPos12 = texPos1 + offset12;

	texPos0 /= texSize;
	texPos3 /= texSize;
	texPos12 /= texSize;

	vec4 result = vec4(0.0);
	result += texture2D(tex, vec2(texPos0.x,  texPos0.y)) * w0.x * w0.y;
	result += texture2D(tex, vec2(texPos12.x, texPos0.y)) * w12.x * w0.y;
	result += texture2D(tex, vec2(texPos3.x,  texPos0.y)) * w3.x * w0.y;

	result += texture2D(tex, vec2(texPos0.x,  texPos12.y)) * w0.x * w12.y;
	result += texture2D(tex, vec2(texPos12.x, texPos12.y)) * w12.x * w12.y;
	result += texture2D(tex, vec2(texPos3.x,  texPos12.y)) * w3.x * w12.y;

	result += texture2D(tex, vec2(texPos0.x,  texPos3.y)) * w0.x * w3.y;
	result += texture2D(tex, vec2(texPos12.x, texPos3.y)) * w12.x * w3.y;
	result += texture2D(tex, vec2(texPos3.x,  texPos3.y)) * w3.x * w3.y;

	return result;
}
#endif

void main()
{
	float xShift = 0.0;
	float yShift = 0.0;

#ifndef ENABLE_FLOAT_TEXTURE
	vec4 shift = texture2D(s_lut_texture, v_texcoord_out) * 255.0;
	float xShift1 = (((shift.r * 256.0 + shift.g) - 32768.0) / u_ratio) / u_shiftImageWidth;
	float yShift1 = (((shift.b * 256.0 + shift.a) - 32768.0) / u_ratio) / u_shiftImageHeight;
	xShift = xShift1;
	yShift = yShift1;
#else
	vec4 shift = texture2D(s_lut_texture, v_texcoord_out);
	float xShift2 = shift.r / u_shiftImageWidth;
	float yShift2 = shift.g / u_shiftImageHeight;
	xShift = xShift2;
	yShift = yShift2;
#endif

	vec2 sample_texcoord = v_texcoord_out + vec2(xShift, yShift);
	vec4 res_color = vec4(0, 0, 0, 0);
#if defined(ENABLE_UVMAP)
	/// fuse current texcoord's offset with sample texcoord's offset
	res_color = texture2D(s_src_texture, sample_texcoord);
	res_color.xy = res_color.xy + vec2(xShift, yShift);
#else

#if defined(DEF_CATMULL_ROM)
	res_color = SampleTextureCatmullRom(s_src_texture, sample_texcoord, vec2(u_Width, u_Height));
#else
	res_color = texture2D(s_src_texture, sample_texcoord);
#endif

#endif
	gl_FragColor = res_color;
}