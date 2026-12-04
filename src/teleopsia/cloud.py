"""The frame in 3D and the camera that looks at it (moderngl, offscreen).

Now: the frame is a surface placed at its distance, the video on it at full sharpness, cut along the outline the data
gives (the things the model outlines, the depth key), on a mid grey: nothing measured is grey. Where the depth jumps
the surface stretches from near to far, so as the camera turns the video is extruded. The camera stands a little back
from where the video was filmed: the frame is an object in the grey.

The past: soft splats (see splat.py). Ghosts: the splats of the last seconds stay where they were, fading, and their light adds up (additively, through
everything). What stays still piles up on itself until it is overexposed; what moves leaves a trail in depth."""

from __future__ import annotations

import numpy as np

GREY = 150  # the space the cloud floats in
BACK = 0.12  # the camera stands this share of the distance to the cloud's middle behind where it was filmed
SIGMA = 0.6  # a splat's spread (σ), × its patch: neighbours overlap
REACH = 3.0  # drawn out to this many σ
NORM = 1 / (2 * np.pi * SIGMA ** 2)  # overlapping splats add up to 1 per pixel

VERT = """
#version 410
in vec2 corner; in vec3 pos; in vec3 col; in float moved; in float size; in float alpha;
uniform mat3 turn; uniform vec3 pivot; uniform float back; uniform float f; uniform vec2 half_size; uniform float margin;
out vec3 v_col; out float v_edge; out float v_z; out float v_moved; out float v_alpha; out vec2 v_q;
void main() {
    vec2 o = f * pos.xy / pos.z;  // where it was in the frame: near the frame's edge, it fades
    float d = min(half_size.x - abs(o.x), half_size.y - abs(o.y));
    v_edge = smoothstep(0.0, 1.0, clamp(d / margin, 0.0, 1.0));
    vec3 p = turn * (pos - pivot) + pivot + vec3(0.0, 0.0, back);
    if (p.z < 0.2) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    vec2 s = f * p.xy / p.z + corner * REACH * SIGMA * size * pos.z / p.z;
    gl_Position = vec4(s.x / half_size.x, -s.y / half_size.y, clamp(p.z / 20.0, 0.0, 1.0) * 2.0 - 1.0, 1.0);
    v_q = corner * REACH;  // in σ
    v_z = p.z; v_moved = moved; v_col = col; v_alpha = alpha;
}
"""
GHOST = """
#version 410
in vec3 v_col; in float v_edge; in float v_z; in float v_moved; in float v_alpha; in vec2 v_q;
uniform float weight; uniform float fade;
layout(location = 0) out vec4 colour;
layout(location = 1) out vec4 data;  // how much ghost, and how far: for the blocks
void main() {
    float g = exp(-0.5 * dot(v_q, v_q)) * NORM * v_alpha;
    if (g < 0.002) discard;
    colour = vec4(v_col * weight * v_edge * g, weight * v_edge * g);
    float k = fade * v_edge * v_moved * g;  // only what moved becomes data
    data = vec4(v_z * k, k, 0.0, 0.0);
}
"""
VERT, GHOST = (s.replace("REACH", f"{REACH:.3f}").replace("SIGMA", f"{SIGMA:.3f}")
                     .replace("NORM", f"{NORM:.5f}") for s in (VERT, GHOST))


MESH = 4  # px (at 1080) between two vertices of the surface
DULL, VIVID = 0.45, 1.7  # colour (saturation ×) toward the key and at the nearest (as splat.py)
SURFACE_VERT = """
#version 410
in vec3 pos; in vec2 uv;
uniform mat3 turn; uniform vec3 pivot; uniform float back; uniform float f; uniform vec2 half_size;
out vec2 v_uv;
void main() {
    vec3 p = turn * (pos - pivot) + pivot + vec3(0.0, 0.0, back);
    vec2 s = f * p.xy / max(p.z, 0.05);
    gl_Position = vec4(s.x / half_size.x, -s.y / half_size.y, clamp(p.z / 20.0, 0.0, 1.0) * 2.0 - 1.0, 1.0);
    v_uv = uv;
}
"""
SURFACE_FRAG = """
#version 410
in vec2 v_uv;
uniform sampler2D frame; uniform sampler2D mask;
uniform vec2 tex; uniform float px; uniform int mode; uniform vec3 hue; uniform vec3 bands[8]; uniform int nbands;
uniform int outline; uniform float line;
out vec4 colour;
void main() {
    vec3 m = texture(mask, v_uv).rgb;  // kept, near, distance
    if (m.r < 0.5) discard;  // cut: a sharp edge, the outline the data gives
    if (outline == 1) {  // the cut's edge, in the hue
        vec2 d = line / tex;
        float k = min(min(texture(mask, v_uv + vec2(d.x, 0.0)).r, texture(mask, v_uv - vec2(d.x, 0.0)).r),
                      min(texture(mask, v_uv + vec2(0.0, d.y)).r, texture(mask, v_uv - vec2(0.0, d.y)).r));
        if (k < 0.5) { colour = vec4(hue, 1.0); return; }
    }
    vec2 uv = px > 1.0 ? (floor(v_uv * tex / px) + 0.5) * px / tex : v_uv;  // big pixels (the cut stays sharp)
    vec3 c = texture(frame, uv).rgb;
    float y = dot(c, vec3(0.299, 0.587, 0.114));
    if (mode == 1) c = hue * min(y * 1.8, 1.0 / max(max(hue.r, hue.g), max(hue.b, 0.01)));  // chroma: one hue, the video's light
    else if (mode == 2) c = bands[min(int(m.b * float(nbands)), nbands - 1)] * (0.35 + 0.9 * y);  // by distance
    else if (mode == 0) c = vec3(y) + (c - vec3(y)) * (DULL + (VIVID - DULL) * m.g);  // vivid by nearness
    colour = vec4(clamp(c, 0.0, 1.0), 1.0);
}
""".replace("VIVID", f"{VIVID:.3f}").replace("DULL", f"{DULL:.3f}")
COLOUR_MODES = ("vivid", "chroma", "bands", "true")


def turn(yaw: float, pitch: float) -> np.ndarray:
    """Rotation (degrees) around the vertical, then the horizontal axis."""
    y, p = np.radians(yaw), np.radians(pitch)
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return (rx @ ry).astype(np.float32)


class Cloud:
    def __init__(self, size: tuple[int, int], step: int, fov: float = 55.0, margin: float = 0.1,
                 back: float = BACK, mesh: int = MESH, grey: int = GREY) -> None:
        import moderngl

        self.w, self.h, self.step, self.back, self.grey = size[0], size[1], step, back, grey
        self.f = 0.5 * self.h / np.tan(np.radians(fov) / 2)
        self.ctx = moderngl.create_standalone_context(require=410)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ghost = self.ctx.program(vertex_shader=VERT, fragment_shader=GHOST)
        for prog in (self.ghost,):
            prog["f"].value = float(self.f)
            prog["half_size"].value = (self.w / 2, self.h / 2)
            prog["margin"].value = float(margin * min(self.w, self.h))  # px over which the cloud fades at the frame's edge
        self.fbo = self.ctx.simple_framebuffer((self.w, self.h), components=4)
        self.quad = self.ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32).tobytes())
        # the ghosts, added up in a float picture, no depth test
        self.light = self.ctx.framebuffer(color_attachments=[self.ctx.texture((self.w, self.h), 4, dtype="f4"),
                                                             self.ctx.texture((self.w, self.h), 4, dtype="f4")])
        self.data = np.zeros((self.h, self.w, 2), np.float32)
        self.depth = np.full((self.h, self.w), np.inf, np.float32)
        self.void = np.ones((self.h, self.w), bool)
        self.layers: list[list] = []  # (vbo, vao, n, age s)
        # the surface: a grid of vertices at their distance, the frame on it as a texture (every pixel of it)
        m = max(1, round(mesh * min(self.w, self.h) / 1080))
        gx, gy = np.arange(0, self.w + m, m).clip(0, self.w), np.arange(0, self.h + m, m).clip(0, self.h)
        self.gx, self.gy = np.unique(gx), np.unique(gy)
        nx, ny = len(self.gx), len(self.gy)
        X, Y = np.meshgrid(self.gx, self.gy)
        self.su = ((X - self.w / 2) / self.f).astype(np.float32).ravel()
        self.sv = ((Y - self.h / 2) / self.f).astype(np.float32).ravel()
        self.uv = np.column_stack([X.ravel() / self.w, Y.ravel() / self.h]).astype(np.float32)
        i = np.arange(nx * ny).reshape(ny, nx)
        a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()
        idx = np.column_stack([a, b, c, b, d, c]).astype(np.int32).ravel()
        self.sprog = self.ctx.program(vertex_shader=SURFACE_VERT, fragment_shader=SURFACE_FRAG)
        self.sprog["f"].value = float(self.f)
        self.sprog["half_size"].value = (self.w / 2, self.h / 2)
        self.svbo = self.ctx.buffer(reserve=nx * ny * 5 * 4)
        self.sibo = self.ctx.buffer(idx.tobytes())
        self.svao = self.ctx.vertex_array(self.sprog, [(self.svbo, "3f 2f", "pos", "uv")], index_buffer=self.sibo)
        self.tframe = self.ctx.texture((self.w, self.h), 3, alignment=1)
        self.tmask = self.ctx.texture((self.w, self.h), 3, dtype="f2", alignment=1)
        self.tframe.repeat_x = self.tframe.repeat_y = self.tmask.repeat_x = self.tmask.repeat_y = False
        self.sprog["frame"].value, self.sprog["mask"].value = 0, 1
        self.sprog["tex"].value = (float(self.w), float(self.h))
        self.style()

    def style(self, pixel: int = 1, colour: str = "vivid", hue=(0, 79, 255), bands=((0, 79, 255),), outline: bool = False) -> None:
        """How the surface shows the video: pixel size (px at 1080), colour mode, its hue (BGR), the bands' colours
        (BGR, near → far), the cut's edge drawn or not."""
        k = min(self.w, self.h) / 1080
        self.sprog["px"].value = float(max(1, round(pixel * k)))
        self.sprog["mode"].value = COLOUR_MODES.index(colour)
        self.sprog["hue"].value = tuple(c / 255 for c in hue[::-1])
        cols = [tuple(c / 255 for c in b[::-1]) for b in list(bands)[:8]]
        self.sprog["bands"].write(np.array(cols + [(0, 0, 0)] * (8 - len(cols)), np.float32).tobytes())
        self.sprog["nbands"].value = len(cols)
        self.sprog["outline"].value = int(outline)
        self.sprog["line"].value = float(max(1, round(2 * k)))

    def _vao(self, prog, vbo):
        return self.ctx.vertex_array(prog, [(self.quad, "2f", "corner"),
                                            (vbo, "3f 3f 1f 1f 1f/i", "pos", "col", "moved", "size", "alpha")],
                                     skip_errors=True)

    def _place(self, prog, yaw: float, pitch: float, pivot: float) -> None:
        prog["turn"].write(turn(yaw, pitch).T.tobytes())  # column-major
        prog["pivot"].value = (0.0, 0.0, float(pivot))
        prog["back"].value = float(self.back * pivot)

    def points(self, img: np.ndarray, z: np.ndarray, moved: np.ndarray | None = None) -> np.ndarray:
        """Frame (BGR, output size) + distance per pixel (+ what moved) → (n, 9) splats: x y z, r g b, moved, size
        (px), alpha: fewer where the picture is flat, and floaters across jumps in depth."""
        from teleopsia import splat

        return splat.points(img, z, moved, self.f, self.step / 2)

    def remember(self, pts: np.ndarray, life: float, most: int) -> None:
        """Keep this frame's splats as a ghost; forget the ones older than `life`."""
        vbo = self.ctx.buffer(pts.tobytes() if len(pts) else b"\0" * 36)
        self.layers.append([vbo, self._vao(self.ghost, vbo), len(pts), 0.0])
        while len(self.layers) > most or self.layers and self.layers[0][3] > life:
            vbo, vao, *_ = self.layers.pop(0)
            vao.release()
            vbo.release()

    def age(self, dt: float) -> None:
        for layer in self.layers:
            layer[3] += dt

    def ghosts(self, yaw: float, pitch: float, pivot: float, life: float, gain: float) -> np.ndarray:
        """→ (h, w, 3) light (0..1 per frame, summed) of the ghosts, seen from the camera now."""
        import moderngl

        self._place(self.ghost, yaw, pitch, pivot)
        self.light.use()
        self.light.clear(0, 0, 0, 0)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE
        for _, vao, n, age in self.layers:
            if n:
                self.ghost["weight"].value = float(gain * (1 - age / life))
                self.ghost["fade"].value = float(1 - age / life)
                vao.render(mode=self.ctx.TRIANGLE_STRIP, vertices=4, instances=n)
        self.ctx.disable(moderngl.BLEND)
        self.ctx.enable(moderngl.DEPTH_TEST)
        out = np.frombuffer(self.light.read(components=4, dtype="f4"), np.float32).reshape(self.h, self.w, 4)[::-1]
        data = np.frombuffer(self.light.read(components=4, attachment=1, dtype="f4"), np.float32).reshape(self.h, self.w, 4)[::-1]
        self.data = data[..., :2].copy()
        return out[..., 2::-1].copy()  # BGR

    def surface(self, img: np.ndarray, z: np.ndarray, keep: np.ndarray, near: np.ndarray, yaw: float, pitch: float,
                pivot: float, dist: np.ndarray | None = None) -> np.ndarray:
        """The frame as a surface at its distance, sharp, cut where `keep` < ½, its colour by `near` (and `dist`, 0..1
        nearest to farthest, for the bands); on grey, seen
        from the camera turned by yaw / pitch (degrees) around a point `pivot` away. Where the depth jumps the surface
        stretches from near to far: turned, the video is extruded. → BGR picture."""
        zz = z[np.minimum(self.gy, self.h - 1)][:, np.minimum(self.gx, self.w - 1)].ravel().astype(np.float32)
        self.svbo.write(np.column_stack([self.su * zz, self.sv * zz, zz, self.uv]).astype(np.float32).tobytes())
        self.tframe.write(np.ascontiguousarray(img[..., ::-1]).tobytes())
        dist = np.zeros_like(keep) if dist is None else dist
        self.tmask.write(np.dstack([keep, near, dist]).astype(np.float16).tobytes())
        self._place(self.sprog, yaw, pitch, pivot)
        self.fbo.use()
        self.fbo.clear(self.grey / 255, self.grey / 255, self.grey / 255, 0.0, depth=1.0)
        self.tframe.use(0)
        self.tmask.use(1)
        self.svao.render()
        out = np.frombuffer(self.fbo.read(components=3), np.uint8).reshape(self.h, self.w, 3)[::-1]
        d = np.frombuffer(self.fbo.read(attachment=-1, components=1, dtype="f4"), np.float32).reshape(self.h, self.w)[::-1]
        self.void = d >= 1.0
        self.depth = np.where(self.void, np.inf, d * 20)
        return out[..., ::-1].copy()
