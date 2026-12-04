"""The point cloud and the camera that looks at it (moderngl, offscreen).

Each point is a pixel of the frame placed at its distance. Seen from where the video was filmed, the picture is whole;
as the camera moves, what the lens never saw opens up: there the flat video shows through. Toward the frame's edges (and
round its middle) the cloud fades into it, so it has no border. Square points, in the
video's colours, or dithered in two (1 bit, ordered).

Ghosts: the points of the last seconds stay where they were, fading, and their light adds up (additively, through
everything). What stays still piles up on itself until it is overexposed; what moves leaves a trail in depth."""

from __future__ import annotations

import numpy as np

VERT = """
#version 410
in vec3 pos; in vec3 col; in float moved;
uniform mat3 turn; uniform vec3 pivot; uniform float f; uniform vec2 half_size; uniform float step; uniform float margin;
out vec3 v_col; out float v_edge; out float v_z; out float v_moved;
void main() {
    vec2 o = f * pos.xy / pos.z;  // where it was in the frame: near the frame's edge, it fades
    float d = min(half_size.x - abs(o.x), half_size.y - abs(o.y));
    float r = length(o / half_size);  // and round: no straight line anywhere
    v_edge = smoothstep(0.0, 1.0, clamp(d / margin, 0.0, 1.0)) * (1.0 - smoothstep(0.62, 1.0, r));
    vec3 p = turn * (pos - pivot) + pivot;
    if (p.z < 0.2) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    vec2 s = f * p.xy / p.z;
    gl_Position = vec4(s.x / half_size.x, -s.y / half_size.y, clamp(p.z / 20.0, 0.0, 1.0) * 2.0 - 1.0, 1.0);
    gl_PointSize = max(1.0, step * pos.z / p.z * 1.08);
    v_z = p.z;
    v_moved = moved;
    v_col = col;
}
"""
FRAG = """
#version 410
in vec3 v_col; in float v_edge;
uniform vec3 ink; uniform vec3 paper; uniform int dither;
out vec4 colour;
const float bayer[16] = float[](0., 8., 2., 10., 12., 4., 14., 6., 3., 11., 1., 9., 15., 7., 13., 5.);
void main() {
    if (dither == 0) { colour = vec4(v_col, max(v_edge, 0.004)); return; }  // alpha: how much of a point (0: the void)
    float l = dot(v_col, vec3(0.299, 0.587, 0.114));
    ivec2 q = ivec2(gl_FragCoord.xy) / CELL % 4;
    float t = (bayer[q.y * 4 + q.x] + 0.5) / 16.0;
    colour = vec4(l > t ? paper : ink, max(v_edge, 0.004));
}
"""


GHOST_FRAG = """
#version 410
in vec3 v_col; in float v_edge; in float v_z; in float v_moved;
uniform float weight; uniform float fade;
layout(location = 0) out vec4 colour;
layout(location = 1) out vec4 data;  // how much ghost, and how far: for the blocks
void main() {
    colour = vec4(v_col * weight * v_edge, weight * v_edge);
    float k = fade * v_edge * v_moved;  // only what moved becomes data
    data = vec4(v_z * k, k, 0.0, 0.0);
}
"""


def turn(yaw: float, pitch: float) -> np.ndarray:
    """Rotation (degrees) around the vertical, then the horizontal axis."""
    y, p = np.radians(yaw), np.radians(pitch)
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return (rx @ ry).astype(np.float32)


class Cloud:
    def __init__(self, size: tuple[int, int], step: int, fov: float = 55.0, ink=(0, 79, 255), paper=(235, 235, 235),
                 dither: bool = False, cell: int = 2, margin: float = 0.2) -> None:
        import moderngl

        self.w, self.h, self.step = size[0], size[1], step
        self.f = 0.5 * self.h / np.tan(np.radians(fov) / 2)
        self.ctx = moderngl.create_standalone_context(require=410)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
        self.prog = self.ctx.program(vertex_shader=VERT, fragment_shader=FRAG.replace("CELL", str(max(1, cell))))
        self.fbo = self.ctx.simple_framebuffer((self.w, self.h), components=4)
        ys, xs = np.mgrid[step // 2:self.h:step, step // 2:self.w:step]
        self.ys, self.xs = ys.ravel(), xs.ravel()
        self.u = (self.xs + 0.5 - self.w / 2).astype(np.float32) / self.f
        self.v = (self.ys + 0.5 - self.h / 2).astype(np.float32) / self.f
        n = len(self.xs)
        self.vbo = self.ctx.buffer(reserve=n * 7 * 4)
        self.vao = self.ctx.vertex_array(self.prog, [(self.vbo, "3f 3f 4x", "pos", "col")])
        self.prog["f"].value = float(self.f)
        self.prog["half_size"].value = (self.w / 2, self.h / 2)
        self.prog["step"].value = float(step)
        self.prog["ink"].value = tuple(c / 255 for c in ink[::-1])  # BGR → RGB
        self.prog["paper"].value = tuple(c / 255 for c in paper[::-1])
        self.prog["dither"].value = int(dither)
        self.prog["margin"].value = float(margin * min(self.w, self.h))  # px over which the cloud fades at the frame's edge
        # the ghosts: fewer points (every other one), added up in a float picture, no depth test
        self.ghost = self.ctx.program(vertex_shader=VERT, fragment_shader=GHOST_FRAG)
        for k in ("f", "half_size", "margin"):
            self.ghost[k].value = self.prog[k].value
        self.ghost["step"].value = float(2 * step)
        self.sparse = ((self.ys // step) % 2 == 0) & ((self.xs // step) % 2 == 0)
        self.light = self.ctx.framebuffer(color_attachments=[self.ctx.texture((self.w, self.h), 4, dtype="f4"),
                                                             self.ctx.texture((self.w, self.h), 4, dtype="f4")])
        self.data = np.zeros((self.h, self.w, 2), np.float32)
        self.depth = np.full((self.h, self.w), np.inf, np.float32)
        self.layers: list[tuple] = []  # (vbo, vao, n, age s)

    def remember(self, pts: np.ndarray, life: float, most: int) -> None:
        """Keep this frame's points (every other one) as a ghost; forget the ones older than `life`."""
        p = pts[self.sparse]
        vbo = self.ctx.buffer(p.tobytes())
        self.layers.append([vbo, self.ctx.vertex_array(self.ghost, [(vbo, "3f 3f 1f", "pos", "col", "moved")]), len(p), 0.0])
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

        self.ghost["turn"].write(turn(yaw, pitch).T.tobytes())
        self.ghost["pivot"].value = (0.0, 0.0, float(pivot))
        self.light.use()
        self.light.clear(0, 0, 0, 0)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE
        for _, vao, n, age in self.layers:
            self.ghost["weight"].value = float(gain * (1 - age / life))
            self.ghost["fade"].value = float(1 - age / life)
            vao.render(mode=self.ctx.POINTS, vertices=n)
        self.ctx.disable(moderngl.BLEND)
        self.ctx.enable(moderngl.DEPTH_TEST)
        out = np.frombuffer(self.light.read(components=4, dtype="f4"), np.float32).reshape(self.h, self.w, 4)[::-1]
        data = np.frombuffer(self.light.read(components=4, attachment=1, dtype="f4"), np.float32).reshape(self.h, self.w, 4)[::-1]
        self.data = data[..., :2].copy()
        return out[..., 2::-1].copy()  # BGR

    def points(self, img: np.ndarray, z: np.ndarray, moved: np.ndarray | None = None) -> np.ndarray:
        """Frame (BGR, output size) + distance per pixel (+ what moved) → (n, 7) points: x y z, r g b, moved."""
        zz = z[self.ys, self.xs].astype(np.float32)
        rgb = img[self.ys, self.xs, ::-1].astype(np.float32) / 255
        m = np.zeros(len(zz), np.float32) if moved is None else moved[self.ys, self.xs].astype(np.float32)
        return np.column_stack([self.u * zz, self.v * zz, zz, rgb, m]).astype(np.float32)

    def draw(self, pts: np.ndarray, yaw: float, pitch: float, pivot: float, behind: np.ndarray | None = None) -> np.ndarray:
        """→ BGR picture, seen from the camera turned by yaw / pitch (degrees) around a point `pivot` away; `behind`
        (BGR, output size) shows where no point lands."""
        self.vbo.orphan(pts.nbytes)
        self.vbo.write(pts.tobytes())
        self.prog["turn"].write(turn(yaw, pitch).T.tobytes())  # column-major
        self.prog["pivot"].value = (0.0, 0.0, float(pivot))
        self.fbo.use()
        self.fbo.clear(0, 0, 0, 0.0, depth=1.0)
        self.vao.render(mode=self.ctx.POINTS, vertices=len(pts))
        out = np.frombuffer(self.fbo.read(components=4), np.uint8).reshape(self.h, self.w, 4)[::-1]  # GL is bottom-up
        pic = out[..., 2::-1].copy()  # and RGB
        self.void = out[..., 3] == 0
        d = np.frombuffer(self.fbo.read(attachment=-1, components=1, dtype="f4"), np.float32).reshape(self.h, self.w)[::-1]
        self.depth = np.where(self.void, np.inf, d * 20)  # the distance of what is drawn (inf: nothing)
        if behind is not None:  # the cloud fades into the flat video at the frame's edges
            a = out[..., 3:4].astype(np.float32) / 255
            pic = (pic * a + behind * (1 - a)).astype(np.uint8)
        return pic
