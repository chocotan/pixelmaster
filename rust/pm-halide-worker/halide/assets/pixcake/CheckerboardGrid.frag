#ifdef GL_ES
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

varying vec2 v_texcoord;
uniform sampler2D s_texture;
uniform float u_degree;
uniform float u_grid_cell_size;
uniform float u_grid_opacity;
uniform float u_grid_gradient;

void main()
{
    vec4 color = texture2D(s_texture, v_texcoord);

    if (u_grid_opacity > 0.0 && u_grid_cell_size > 0.0)
    {
        vec2 cellPos = gl_FragCoord.xy / u_grid_cell_size;
        float pattern = cos(cellPos.x * 3.14159) * cos(cellPos.y * 3.14159);
        float halfW = mix(0.001, 0.9, u_grid_gradient);
        float darkFactor = 1.0 - smoothstep(0.15 - halfW, 0.15 + halfW, pattern);
        float darken = 1.0 - u_grid_opacity * darkFactor;
        color.rgb *= darken;
    }

    gl_FragColor = mix(texture2D(s_texture, v_texcoord), color, u_degree);
}