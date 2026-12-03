"""Lighting for the solid (untextured) model.

pyqtgraph's built-in "shaded" shader lights from a fixed direction
behind and below the viewer, so faces turned towards the camera got only
its 20% ambient term: the model looked almost black. This one is a
simple studio setup in eye space, two-sided (mesh normals from Poisson
are not always outward):

- a general ambient light, so nothing is ever black;
- a headlight from the camera, so whatever you look at is lit;
- a key light from the upper left, for relief.

`u_strength` scales it all (View > Lighting).
"""

from __future__ import annotations

from pyqtgraph.opengl import shaders

SHADER_NAME = "hylomorph_lit"
LEVELS = {"Soft": 0.8, "Normal": 1.0, "Bright": 1.3, "Very bright": 1.7}
DEFAULT_LEVEL = "Normal"

_program = shaders.ShaderProgram(
    SHADER_NAME,
    [
        shaders.VertexShader(
            """
            uniform mat4 u_mvp;
            uniform mat3 u_normal;
            attribute vec4 a_position;
            attribute vec3 a_normal;
            attribute vec4 a_color;
            varying vec4 v_color;
            varying vec3 v_normal;
            void main() {
                v_normal = normalize(u_normal * a_normal);
                v_color = a_color;
                gl_Position = u_mvp * a_position;
            }
            """
        ),
        shaders.FragmentShader(
            """
            #ifdef GL_ES
            precision mediump float;
            #endif
            uniform float u_strength;
            varying vec4 v_color;
            varying vec3 v_normal;
            void main() {
                vec3 n = normalize(v_normal);
                float head = abs(n.z);
                float key = abs(dot(n, normalize(vec3(-0.35, 0.6, 0.72))));
                float light = (0.38 + 0.42 * head + 0.30 * key) * u_strength;
                vec3 rgb = v_color.rgb * light;
                // Soft roll-off instead of a hard clip when very bright.
                rgb = rgb / (1.0 + max(rgb - 1.0, 0.0));
                gl_FragColor = vec4(rgb, v_color.a);
            }
            """
        ),
    ],
    uniforms={"u_strength": [LEVELS[DEFAULT_LEVEL]]},
)


def set_strength(value: float) -> None:
    _program.setUniformData("u_strength", [float(value)])
