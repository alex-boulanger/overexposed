import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hyperopsia.glitch.plan import plan as make_events
from overexposed_studio.graph import Edge, Job, Node, Project
from overexposed_studio.render import Window, render
from shared.media import probe
from tests.test_m0 import make_video


def graph(path: Path, *, mosh_hud: bool = False, intensity: float = 1.0) -> Project:
    nodes = [
        Node(id="source", kind="source", path=path),
        Node(id="hud", kind="hud"),
        Node(id="mosh", kind="datamosh", intensity=intensity),
        Node(id="mix", kind="composite"),
        Node(id="export", kind="export"),
    ]
    edges = [
        ("source", "video", "hud", "video"),
        ("hud", "signals", "mosh", "signals"),
        ("hud", "overlay", "mix", "overlay"),
        ("source", "audio", "export", "audio"),
    ]
    if mosh_hud:
        edges += [("source", "video", "mix", "video"), ("mix", "video", "mosh", "video"),
                  ("mosh", "video", "export", "video")]
    else:
        edges += [("source", "video", "mosh", "video"), ("mosh", "video", "mix", "video"),
                  ("mix", "video", "export", "video")]
    return Project(
        schema_version=1, seed=7, nodes=nodes,
        edges=[Edge(source=src, output=out, target=dst, input=port) for src, out, dst, port in edges],
    )


@pytest.mark.parametrize("index, port, message", [(0, "audio", "Incompatible"), (2, "signals", "Incompatible")])
def test_bad_connections(tmp_path, index, port, message):
    project = graph(tmp_path / "source.mp4")
    project.edges[index].output = port
    with pytest.raises(ValueError, match=message):
        project.plan()


def test_incomplete_and_cyclic_graph(tmp_path):
    project = graph(tmp_path / "source.mp4")
    project.edges.pop()
    with pytest.raises(ValueError, match=r"Connect export\.video"):
        project.plan()
    assert Project.model_validate_json(project.model_dump_json()) == project

    project = graph(tmp_path / "source.mp4")
    project.edges[4].source = "mix"
    with pytest.raises(ValueError, match="cycle"):
        project.plan()


def test_two_hud_routes(tmp_path, monkeypatch):
    plans = []

    def record_plan(*args):
        events = make_events(*args)
        plans.append(events.to_json())
        return events

    monkeypatch.setattr("overexposed_studio.render.glitch_plan", record_plan)
    clip = make_video(tmp_path / "source.mp4", seconds=5.25, size="320x180")
    intermediates = []
    windows = Window(540, 960, 12, 0.25, 5)
    for post in (False, True):
        work = tmp_path / str(post)
        output = tmp_path / f"{post}.mp4"
        render(Job(project=graph(clip, mosh_hud=post), mode="preview", start=0.25, duration=5, work=work, output=output))
        info = probe(output)
        assert info.has_audio
        assert (info.width, info.height, info.fps) == (540, 960, 12)
        assert info.duration == pytest.approx(5, abs=1 / 12)
        streams = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(output),
        ]))["streams"]
        assert streams[0]["nb_frames"] == "60"
        assert float(streams[0]["duration"]) == pytest.approx(float(streams[1]["duration"]), abs=1 / 12)
        intermediates.append(work / "3" / "video.mkv")

    assert plans[0] == plans[1]
    overlay_path = tmp_path / "False" / "1" / "video.mkv"
    with_hud_last = windows.read(intermediates[0])
    with_hud_first = windows.read(intermediates[1])
    hud = windows.read(overlay_path, packed=True)
    visible_change = False
    for last, first, packed in zip(with_hud_last, with_hud_first, hud, strict=True):
        opaque = packed[:, 540:, 1] == 255
        assert np.array_equal(last[opaque], packed[:, :540][opaque])
        visible_change |= bool(np.any(first[opaque] != last[opaque]))
    assert visible_change


def test_worker_exports_silent_clip(tmp_path):
    clip = make_video(tmp_path / "source.mp4", seconds=1, audio=False, size="160x90", fps=8)
    project = graph(clip)
    project.edges = [Edge(source="source", output=port, target="export", input=port) for port in ("video", "audio")]
    output = tmp_path / "export.mp4"
    job = Job(project=project, mode="export", work=tmp_path / "work", output=output)
    worker = subprocess.run(
        [sys.executable, "-m", "overexposed_studio.worker", "render"], input=job.model_dump_json(),
        text=True, capture_output=True, check=True,
    )
    status = [json.loads(line) for line in worker.stdout.splitlines()]
    assert status[-1] == {"event": "result", "path": str(output)}
    info = probe(output)
    assert (info.width, info.height, info.fps, info.has_audio) == (1080, 1920, 8, False)


def test_missing_source_can_be_relinked(tmp_path):
    project = graph(tmp_path / "moved.mp4")
    job = Job(project=project, mode="preview", work=tmp_path / "work", output=tmp_path / "out.mp4")
    with pytest.raises(ValueError, match="Relink the missing source"):
        render(job)
    assert not job.output.exists()
    project.nodes[0].path = make_video(tmp_path / "new.mp4", seconds=1, size="160x90", fps=8)
    project.edges = [
        Edge(source="source", output="video", target="export", input="video"),
    ]
    render(job)
    assert not probe(job.output).has_audio


@pytest.mark.parametrize("kind, params", [
    ("genloss", {"passes": 1.5}),
    ("feedback", {"mode": "flow"}),
    ("chroma", {"intensity": 2}),
    ("chroma", {"offset_x": -0.26}),
    ("chroma", {"offset_y": True}),
    ("hud", {"motion_arrows": 1}),
    ("wake", {"amount": 0.3}),
])
def test_node_settings_validate_against_the_catalog(kind, params):
    with pytest.raises(ValueError):
        Node(id="effect", kind=kind, params=params)


def test_existing_datamosh_setting_round_trips():
    node = Node.model_validate_json('{"id":"mosh","kind":"datamosh","intensity":0.75}')
    assert node.settings() == {"intensity": 0.75}
    node.params["intensity"] = 0.25
    assert Node.model_validate_json(node.model_dump_json()).settings() == {"intensity": 0.25}


def test_integer_setting_is_normalized_from_json_number():
    node = Node.model_validate_json('{"id":"loss","kind":"genloss","params":{"passes":2.0}}')
    assert type(node.settings()["passes"]) is int


def test_shared_glitch_events_drive_video_and_audio(tmp_path, monkeypatch):
    from hyperopsia.glitch import video as codec
    from hyperopsia.glitch.audio import glitch_audio

    planned, video_events, audio_events = [], [], []

    def record_plan(*args):
        events = make_events(*args)
        planned.append(events)
        return events

    def record_video(src, work, name, events, **kwargs):
        result = original_video(src, work, name, events, **kwargs)
        video_events.append((events, result[2]["datamosh"]))
        return result

    def record_audio(src, work, events, **kwargs):
        result = glitch_audio(src, work, events, **kwargs)
        audio_events.append((events, result[1]))
        return result

    original_video = codec.mosh_bitstream
    monkeypatch.setattr("overexposed_studio.render.glitch_plan", record_plan)
    monkeypatch.setattr(codec, "mosh_bitstream", record_video)
    monkeypatch.setattr("overexposed_studio.render.glitch_audio", record_audio)
    clip = make_video(tmp_path / "source.mp4", seconds=4, fps=12, size="160x90")
    project = graph(clip, intensity=0)
    project.nodes += [Node(id="events", kind="glitch_events", params={"intensity": 1}),
                      Node(id="sound", kind="audio_glitch")]
    project.edges = [edge for edge in project.edges if (edge.target, edge.input) != ("export", "audio")]
    project.edges += [
        Edge(source=source, output=output, target=target, input=port)
        for source, output, target, port in [
            ("hud", "signals", "events", "signals"), ("events", "events", "mosh", "events"),
            ("source", "audio", "sound", "audio"), ("events", "events", "sound", "events"),
            ("sound", "audio", "export", "audio"),
        ]
    ]
    with pytest.raises(ValueError, match="Connect either signals or events to Datamosh"):
        project.plan()
    project.edges = [edge for edge in project.edges if (edge.target, edge.input) != ("mosh", "signals")]
    project = Project.model_validate_json(project.model_dump_json())
    output = tmp_path / "shared.mp4"
    render(Job(project=project, mode="preview", duration=4, work=tmp_path / "work", output=output))
    (events,) = planned
    [(video_plan, video_report)] = video_events
    [(audio_plan, audio_report)] = audio_events
    assert video_plan is events and audio_plan is events
    assert events.drops and events.blooms
    assert video_report == {"dropped": events.drops, "bloomed": events.blooms}
    assert audio_report["crush_bursts"] == len(events.drops)
    assert audio_report["stutters"] == len(events.blooms)
    assert probe(output).duration == pytest.approx(4, abs=1 / 12)
    assert probe(output).has_audio

    import cv2

    node = next(node for node in project.nodes if node.id == "events")
    node.params["intensity"] = 0
    still = tmp_path / "events.png"
    render(Job(project=project, mode="still", node_id="events", work=tmp_path / "still", output=still))
    assert cv2.imread(str(still)).shape == (220, 540, 3)
    assert len(planned) == 1


def test_new_effects_on_video_and_audio_branches(tmp_path):
    from hyperopsia.glitch.audio import read_wav

    clip = make_video(tmp_path / "source.mp4", seconds=2, size="320x180", fps=12)
    project = Project(
        schema_version=1, seed=7,
        nodes=[
            Node(id="source", kind="source", path=clip),
            Node(id="chroma", kind="chroma", params={"intensity": 0.7}),
            Node(id="loss", kind="genloss", params={"passes": 2}),
            Node(id="feedback", kind="feedback", params={"mode": "rotate"}),
            Node(id="wake", kind="wake"),
            Node(id="mix", kind="mix", params={"amount": 0.25}),
            Node(id="motion", kind="motion"),
            Node(id="audio", kind="audio_glitch", params={"intensity": 0.9}),
            Node(id="export", kind="export"),
        ],
        edges=[
            Edge(source=src, output=out, target=dst, input=port)
            for src, out, dst, port in [
                ("source", "video", "chroma", "video"),
                ("chroma", "video", "loss", "video"),
                ("loss", "video", "feedback", "video"),
                ("feedback", "video", "wake", "video"),
                ("wake", "video", "mix", "video"),
                ("source", "video", "mix", "blend"),
                ("mix", "video", "export", "video"),
                ("source", "video", "motion", "video"),
                ("motion", "signals", "audio", "signals"),
                ("source", "audio", "audio", "audio"),
                ("audio", "audio", "export", "audio"),
            ]
        ],
    )
    work, output = tmp_path / "work", tmp_path / "preview.mp4"
    stages = []
    render(Job(project=project, mode="preview", work=work, output=output),
           lambda stage, _: stages.append(stage))
    assert stages == [
        "Preparing source", "Chroma drift", "Generation loss", "Frame feedback", "Autophagia wake",
        "Video mix", "Motion analysis", "Audio glitch", "Encoding MP4", "Done",
    ]
    clean, rate = read_wav(work / "0" / "audio.wav")
    glitched, out_rate = read_wav(work / "7" / "audio_glitch.wav")
    assert out_rate == rate and glitched.shape == clean.shape
    assert not np.array_equal(glitched, clean)

    window = Window(540, 960, 12, 0, 2)
    from contextlib import closing
    with (
        closing(window.read(work / "0" / "video.mkv")) as clean_video,
        closing(window.read(work / "4" / "video.mkv")) as wake_video,
        closing(window.read(work / "5" / "video.mkv")) as mix_video,
    ):
        a, b, mixed = next(clean_video), next(wake_video), next(mix_video)
    assert np.any(a != b)
    assert np.allclose(mixed, 0.25 * a + 0.75 * b, atol=1)
    info = probe(output)
    assert info.has_audio and info.duration == pytest.approx(2, abs=1 / 12)


def test_hud_still_preserves_defaults_and_switches_layers(tmp_path, monkeypatch):
    import cv2

    from overexposed_studio.render import measure

    signals = []

    def record_measure(*args, **kwargs):
        measured = measure(*args, **kwargs)
        signals.append(measured)
        return measured

    monkeypatch.setattr("overexposed_studio.render.measure", record_measure)
    clip = make_video(tmp_path / "source.mp4", seconds=1, size="160x90", fps=8)
    project = graph(clip)
    hud = project.nodes[1]
    project.nodes = project.nodes[:2]  # The graph can still be a draft.
    project.edges = project.edges[:1]

    def still(target, name, params):
        hud.params = params
        output = tmp_path / f"{name}.png"
        job = Job(project=project, mode="still", node_id=target, duration=0.5, work=tmp_path / name, output=output)
        render(job)
        image = cv2.imread(str(output))
        assert image.shape == (960, 540, 3)
        return image

    source = still("source", "source-frame", {})
    classic = still("hud", "classic", {})
    assert not np.array_equal(source, classic)
    assert np.array_equal(classic, still("hud", "explicit-classic", {"layout": "classic", "palette": "terminal"}))
    assert np.array_equal(source, still("hud", "transparent", {"opacity": 0.0}))
    params = {"layout": "seeded", "palette": "error", "density": 1.5, "opacity": 0.5}
    seeded = still("hud", "seeded", params)
    assert not np.array_equal(classic, seeded)
    assert np.array_equal(seeded, still("hud", "repeat", params))
    assert not np.array_equal(seeded, still("hud", "palette", {**params, "palette": "corporate"}))

    hidden = dict.fromkeys(("motion_arrows", "stats", "histogram", "ticker"), False)
    assert np.array_equal(source, still("hud", "hidden", {**hidden, "layout": "seeded"}))
    for layer in hidden:
        enabled = still("hud", layer, {**hidden, "layout": "motion", layer: True})
        assert not np.array_equal(source, enabled), layer
    assert all(measured == signals[0] for measured in signals)


def test_chroma_offsets_in_still_job(tmp_path):
    import cv2

    clip = make_video(tmp_path / "source.mp4", seconds=1, size="160x90", fps=8)
    chroma = Node(id="chroma", kind="chroma")
    project = Project(
        schema_version=1, seed=7,
        nodes=[Node(id="source", kind="source", path=clip), chroma],
        edges=[Edge(source="source", output="video", target=chroma.id, input="video")],
    )

    def still(name, params=None):
        chroma.params = params or {}
        output = tmp_path / f"{name}.png"
        job = Job(project=project, mode="still", node_id="source" if params is None else chroma.id,
                  duration=0.25, work=tmp_path / name, output=output)
        render(job)
        return cv2.imread(str(output))

    clean = still("clean")
    offset = {"mode": "offset"}
    assert np.array_equal(clean, still("zero", offset))
    assert np.array_equal(still("legacy", {"intensity": 0.7}),
                          still("intensity", {**offset, "mode": "intensity", "intensity": 0.7, "offset_x": 0.25, "swap": True}))
    wrapped = still("wrap", {**offset, "offset_x": -0.25, "offset_y": 0.25})
    assert not np.array_equal(wrapped, clean)
    assert not np.array_equal(wrapped, still("opposite", {**offset, "offset_x": 0.25, "offset_y": -0.25}))
    assert not np.array_equal(wrapped, still("clamp", {**offset, "offset_x": -0.25, "offset_y": 0.25, "border": "clamp"}))
    assert not np.array_equal(clean, still("swap", {**offset, "swap": True}))


@pytest.mark.parametrize("target, stages", [
    ("motion", ["Preparing source", "Motion analysis"]),
    ("audio", ["Preparing source", "Motion analysis", "Audio glitch"]),
    ("export", ["Preparing source", "Preparing export frame"]),
])
def test_node_still_renders_its_dependencies(tmp_path, target, stages):
    import cv2

    clip = make_video(tmp_path / "source.mp4", seconds=1, size="160x90", fps=8)
    project = Project(
        schema_version=1, seed=7,
        nodes=[
            Node(id="source", kind="source", path=clip),
            Node(id="motion", kind="motion"),
            Node(id="audio", kind="audio_glitch"),
            Node(id="export", kind="export"),
            Node(id="unfinished", kind="mix"),
        ],
        edges=[
            Edge(source="source", output="video", target="motion", input="video"),
            Edge(source="source", output="audio", target="audio", input="audio"),
            Edge(source="motion", output="signals", target="audio", input="signals"),
            Edge(source="source", output="video", target="export", input="video"),
        ],
    )
    output = tmp_path / "node.png"
    progress, timings = [], []
    render(Job(project=project, mode="still", node_id=target, duration=0.5, work=tmp_path / "work", output=output),
           lambda stage, _: progress.append(stage), lambda node, ms: timings.append((node, ms)))
    assert progress == [*stages, "Done"]
    started = [node for node, ms in timings if ms is None]
    finished = [node for node, ms in timings if ms is not None]
    assert started == [*finished, None] and finished[-1] == target
    assert all(ms >= 0 for _, ms in timings if ms is not None)
    image = cv2.imread(str(output))
    assert image.shape[:2] == (960 if target == "export" else 220, 540)
    assert image.std() > 0
