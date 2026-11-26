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

uniform sampler2D s_texture;
uniform lowp float u_hor_interval;
uniform lowp float u_ver_interval;
varying highp vec2 v_texcoordOut;


// Change these 2 defines to change precision
#define toVec(x) x.rgb

#define s2(a, b)                { vec3 tmp = a; a = min(a, b); b = max(tmp, b); }
#define mn3(a, b, c)			s2(a, b); s2(a, c);
#define mx3(a, b, c)			s2(b, c); s2(a, c);

#define mnmx3(a, b, c)			mx3(a, b, c); s2(a, b);                                   // 3 exchanges
#define mnmx4(a, b, c, d)		s2(a, b); s2(c, d); s2(a, c); s2(b, d);                   // 4 exchanges
#define mnmx5(a, b, c, d, e)	s2(a, b); s2(c, d); mn3(a, c, e); mx3(b, d, e);           // 6 exchanges
#define mnmx6(a, b, c, d, e, f) s2(a, d); s2(b, e); s2(c, f); mn3(a, b, c); mx3(d, e, f); // 7 exchanges

void main()
{
    vec3 v[6];
    float hor = u_hor_interval;
    float ver = u_ver_interval;

    v[0] = texture2D(s_texture, v_texcoordOut + vec2(-hor, -ver)).rgb;
    v[1] = texture2D(s_texture, v_texcoordOut + vec2( 0.0, -ver)).rgb;
    v[2] = texture2D(s_texture, v_texcoordOut + vec2(+hor, -ver)).rgb;
    v[3] = texture2D(s_texture, v_texcoordOut + vec2(-hor,  0.0)).rgb;
    vec4 center = texture2D(s_texture, v_texcoordOut);
    v[4] = center.rgb;
    v[5] = texture2D(s_texture, v_texcoordOut + vec2(+hor,  0.0)).rgb;

    // Starting with a subset of size 6, remove the min and max each time
    mnmx6(v[0], v[1], v[2], v[3], v[4], v[5]);
    v[5] = texture2D(s_texture, v_texcoordOut + vec2(-hor, +ver)).rgb;
    mnmx5(v[1], v[2], v[3], v[4], v[5]);
    v[5] = texture2D(s_texture, v_texcoordOut + vec2( 0.0, +ver)).rgb;
    mnmx4(v[2], v[3], v[4], v[5]);
    v[5] = texture2D(s_texture, v_texcoordOut + vec2(+hor, +ver)).rgb;
    mnmx3(v[3], v[4], v[5]);

    /// 保留原图 alpha
    gl_FragColor = vec4(v[4], center.a);
}
