"""Replay the illustrated PushT cases on CPU and draw the README results from the audit."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jepa_open.common import SEEDS, errors, load, require
from jepa_open.simulation import PushTWrapper, check_pusher, fixed, run_commands, second_goal

MEDIA = ROOT / "docs/media"
INK, MUTED, RULE = "#132c48", "#4a6278", "#dae5ef"
BLUE, TEAL, VIOLET, ORANGE = "#2857bc", "#087773", "#6b40ac", "#c5530b"
SHAPE = "M-60 0H60V30H15V120H-15V30H-60Z"
WIDTH = 1080


def search_cases():
    record = json.loads((MEDIA / "search-20.json").read_text())
    i, seed = record["index"], record["seed"]
    inputs, rows = load("targets"), load("search")
    require(int(inputs["seed"][i]) == seed, "Wrong original search seed")
    world = PushTWrapper()
    try:
        for key, label, encoders in (
            ("raw", "Native", "DINOv2 / DINOv2"),
            ("MM", "MM", "MobileNet / MobileNet"),
            ("VM", "VM", "ViT-B / MobileNet"),
            ("MV", "MV", "MobileNet / ViT-B"),
        ):
            cmd = np.asarray(record["controls"][key], dtype="f4")
            frames, states = world.rollout(seed, inputs["initial"][i].copy(), cmd)
            np.testing.assert_array_equal(frames["visual"][0], inputs["rgb0"][i, 0])
            np.testing.assert_array_equal(states[-1], rows[key][i])
            yield label, encoders, states, rows["target"][i], None
    finally:
        world.close()


def fixed_cases(study, index):
    seed = SEEDS[study] + index
    src, ref = fixed(seed)
    if study == "single":
        data = load("J")
        require(data["seed"][index] == seed, "Wrong single-decision seed")
        actions = [data["pick_C." + task][index] for task in ("pos", "ang")]
        expected = [data["err_C." + task][index] for task in ("pos", "ang")]
        goals = [ref["goal"]] * 2
        names = ["Match position", "Match orientation"]
    else:
        data = load("retarget")
        # Two targets, the separate readout and its position score.
        actions = data["cost"][index, :, 1, :, 0].argmin(-1)
        np.testing.assert_array_equal(actions, data["pick"][index, :, 1, 0])
        expected = [
            load("response")["errors"][index, actions[0]],
            data["second"][index, actions[1]],
        ]
        goals = [ref["goal"], second_goal(seed, src, ref)[0]]
        names = ["Original goal", "New goal"]
    for k, choice in enumerate(actions):
        path, _ = run_commands(seed, ref, src["action"][choice])
        check_pusher(path[-1], goals[k])
        np.testing.assert_allclose(errors(path[-1], goals[k]), expected[k], rtol=0, atol=1e-4)
        states = np.vstack((ref["history"][-1], path))
        yield names[k], f"Push #{choice}", states, goals[k], k if study == "single" else 0


def svg(h, items, width=WIDTH):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{h}" '
        f'viewBox="0 0 {width} {h}" font-family="DejaVu Sans, Arial, sans-serif">\n'
        '<rect width="100%" height="100%" fill="white"/>\n' + "\n".join(items) + "\n</svg>\n"
    )


def text(x, y, label, size=22, color=INK, bold=False, anchor="start"):
    weight = 700 if bold else 400
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
        f'fill="{color}" text-anchor="{anchor}">{label}</text>'
    )


def line(x, y, end, bottom, color=RULE, width=2):
    return (
        f'<path d="M{x} {y}L{end} {bottom}" fill="none" stroke="{color}" '
        f'stroke-linecap="round" stroke-width="{width}"/>'
    )


def dot(x, y, r, fill, edge="white", width=2):
    return (
        f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{edge}" stroke-width="{width}"/>'
    )


def camera(cases, w, h):
    """Crop the unused surrounding workspace once for all panels and all time steps."""
    states = np.vstack([np.vstack((path, goal)) for _, _, path, goal, _ in cases])
    x = np.array([-60, 60, 60, 15, 15, -15, -15, -60])
    y = np.array([0, 0, 30, 30, 120, 120, 30, 30])
    a = states[:, 4, None].astype(float)
    bx = states[:, 2, None] + x * np.cos(a) - y * np.sin(a)
    by = states[:, 3, None] + x * np.sin(a) + y * np.cos(a)
    lo = np.minimum([bx.min(), by.min()], states[:, :2].min(0) - 15)
    hi = np.maximum([bx.max(), by.max()], states[:, :2].max(0) + 15)
    scale = min((np.array([w, h]) - 36) / (hi - lo))
    return scale, (lo + hi) / 2


def stage(path, goal, step, scale, centre, x, y):
    def block(p, style):
        return (
            f'<path transform="translate({p[2]} {p[3]}) rotate({np.degrees(float(p[4]))})" '
            f'd="{SHAPE}" {style} stroke-linejoin="round"/>'
        )

    p = path[step]
    trail = " ".join(f"{a},{b}" for a, b in path[: step + 1, :2])
    return [
        f'<g transform="translate({x} {y}) scale({scale}) translate({-centre[0]} {-centre[1]})">',
        block(goal, 'fill="#ffe5c4"'),
        f'<polyline points="{trail}" fill="none" stroke="#8daef0" stroke-width="{3 / scale}" '
        'stroke-linejoin="round" stroke-linecap="round"/>',
        block(p, f'fill="{TEAL}" stroke="#045458" stroke-width="{1.4 / scale}"'),
        block(
            goal,
            f'fill="none" stroke="white" stroke-width="{5 / scale}" stroke-dasharray="{7 / scale} {4 / scale}"',
        ),
        block(
            goal,
            f'fill="none" stroke="{ORANGE}" stroke-width="{3 / scale}" stroke-dasharray="{7 / scale} {4 / scale}"',
        ),
        dot(goal[2], goal[3], 5 / scale, ORANGE, width=1.5 / scale),
        dot(p[2], p[3], 4 / scale, "white", "#014a49", 1.6 / scale),
        dot(p[0], p[1], 15, BLUE, width=2 / scale),
        "</g>",
    ]


def frame(cases, step, compact=False):
    four = len(cases) == 4
    col = WIDTH // len(cases)
    w, h = col - 18, 194 if four else 314
    top = 84 if four else 65
    scale, centre = camera(cases, w, h)
    out = [
        '<defs><pattern id="grid" width="25" height="25" patternUnits="userSpaceOnUse">'
        '<circle cx="3" cy="3" r="1.3" fill="#d1deea"/></pattern></defs>'
    ]
    for i, (label, meta, path, target, task) in enumerate(cases):
        row, column = divmod(i, 2) if compact else (0, i)
        left, mid = column * col + 9, (column + 0.5) * col
        out.append(f'<g transform="translate(0 {row * 342})">')
        if four:
            out += [
                text(mid, 37, label, 27, INK, True, "middle"),
                text(mid, 66, meta, 19, MUTED, anchor="middle"),
            ]
        else:
            out += [
                text(left + 13, 42, label, 29, INK, True),
                text(left + w - 13, 41, meta, 24, VIOLET, True, "end"),
            ]
        for fill in ("#f1f6fb", "url(#grid)"):
            out.append(
                f'<rect x="{left}" y="{top}" width="{w}" height="{h}" rx="14" fill="{fill}"/>'
            )
        out.extend(stage(path, target, step, scale, centre, mid, top + h / 2))
        pos, angle = errors(path[-1], target)
        y = top + h + 40
        if not four:
            out.append(text(left + 12, y, "Final error", 23, MUTED))
        for k, number in enumerate((f"{pos:.2f} px", f"{angle:.2f}°")):
            offset = (-60, 61) if four else (34, 187)
            out.append(
                text(
                    mid + offset[k],
                    y,
                    number,
                    22 if four else 26,
                    VIOLET if task == k else INK,
                    task == k or four,
                    "middle",
                )
            )
        out.append("</g>")
    width = WIDTH // 2 if compact else WIDTH
    footer = top + h + 106 + (342 if compact else 0)
    out += [
        line(17, footer - 44, width - 17, footer - 44),
        f'<path d="{SHAPE}" transform="translate(35 {footer - 20}) scale(.2)" fill="{TEAL}"/>',
        text(59, footer, "Block", 22),
        dot(178, footer - 8, 11, BLUE, BLUE, 0),
        text(200, footer, "Pusher", 22),
        f'<path d="{SHAPE}" transform="translate(340 {footer - 20}) scale(.21)" '
        f'fill="#ffe5c4" stroke="{ORANGE}" stroke-width="10" stroke-dasharray="19 9"/>',
        text(365, footer, "Goal", 22),
    ]
    if compact:
        out.append(text(521, footer, f"{step:02d}/25", 22, MUTED, anchor="end"))
    else:
        out += [
            line(560, footer - 8, 877, footer - 8, RULE, 6),
            line(560, footer - 8, 560 + 317 * step / 25, footer - 8, BLUE, 6),
            text(1056, footer, f"Step {step:02d} / 25", 22, MUTED, anchor="end"),
        ]
    return svg(footer + 23, out, width)


def animation(dest, cases, compact=False):
    cases = list(cases)
    for label, meta, path, goal, _ in cases:
        np.testing.assert_array_equal(cases[0][2][0], path[0])
        require(len(path) == 26, "Expected reset and 25 physical steps")
        print(label, meta, errors(path[-1], goal).round(2), flush=True)
    with TemporaryDirectory() as scratch:
        for i in range(26):
            (Path(scratch) / f"{i:02d}.svg").write_text(frame(cases, i, compact))
        # Preserve the 25 discrete controls. Pause on the start and the terminal state.
        graph = (
            "setpts='PTS+7*gt(N,0)',split[a][b];[a]palettegen[p];"
            "[b][p]paletteuse=dither=none:diff_mode=rectangle"
        )
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-threads",
                "1",
                "-framerate",
                "10",
                "-i",
                str(Path(scratch) / "%02d.svg"),
                "-filter_complex_threads",
                "1",
                "-filter_complex",
                graph,
                "-vsync",
                "vfr",
                "-loop",
                "0",
                "-final_delay",
                "245",
                str(dest),
            ],
            check=True,
        )


def matching_plot(out):
    study = json.loads((ROOT / "results/verified/audit.json").read_text())["matching"]
    means, tests = study["means"], study["contrasts"]
    items = [
        "<title>Perception and readout matching in the independent position experiment</title>",
        "<desc>Refining perception raises position error with the original readout and lowers it "
        "with the recalibrated readout. Only the interaction and conditional gain exclude zero "
        "among the three contrasts shown.</desc>",
        text(25, 40, "Mean position error (px)", 26, INK, True),
    ]

    def point(x, y, color):
        if color == BLUE:
            return dot(x, y, 9, color)
        return (
            f'<rect x="{x - 8}" y="{y - 8}" width="16" height="16" '
            f'fill="{color}" stroke="white" stroke-width="2"/>'
        )

    def ypos(value):
        return 110 + (14.5 - value) * 116

    for tick in (12.5, 13, 13.5, 14, 14.5):
        y = ypos(tick)
        items += [line(187, y, 404, y), text(68, y + 7, f"{tick:.1f}", 18, MUTED, anchor="end")]
    for a, b, mark, color, title in [
        ("C", "X", 35, BLUE, "Initial perception"),
        ("F", "Y", 284, TEAL, "Refined perception"),
    ]:
        y, z = ypos(means[a]), ypos(means[b])
        items += [
            point(mark, 69, color),
            text(mark + 19, 76, title, 20, color),
            line(187, y, 404, z, color, 4.5),
            point(187, y, color),
            point(404, z, color),
            text(169, y + 7, f"{a} {means[a]:.2f}", 20, color, True, "end"),
            text(422, z + 7, f"{b} {means[b]:.2f}", 20, color, True),
        ]
    items += [
        text(187, 383, "Original R₀", 21, INK, True, "middle"),
        text(404, 383, "Recalibrated R₊", 21, INK, True, "middle"),
    ]

    def xpos(value):
        return 724 + 92 * value

    gains = [
        text(582, 40, "Paired gains (px)", 26, INK, True),
        text(582, 76, "Adjusted intervals across five tests", 20, MUTED),
    ]
    for tick in range(-1, 4):
        x = xpos(tick)
        gains += [text(x, 383, str(tick).replace("-", "−"), 19, MUTED, anchor="middle")]
    for y, key, label in [
        (155, "I", "Matching interaction"),
        (238, "X-Y", "Refinement at R₊ (X − Y)"),
        (321, "C-Y", "New pair (C − Y)"),
    ]:
        row = tests[key]
        gain = row["gain"]
        color = TEAL if row["lower"] > 0 else MUTED
        gains += [
            text(582, y - 29, label, 21, INK),
            text(1048, y - 29, f"{gain:+.3f}".replace("-", "−"), 22, color, True, "end"),
            line(584, y, 1046, y, "#edf2f6"),
            line(xpos(0), y - 17, xpos(0), y + 17, "#8397a9", 2.3),
            line(xpos(row["lower"]), y, xpos(row["upper"]), y, color, 5),
            dot(xpos(gain), y, 9, color),
        ]
    gains.append(line(584, 351, 1046, 351))
    (out / "matching.svg").write_text(svg(406, [*items, line(550, 24, 550, 389), *gains]))
    stacked = [
        *items,
        line(25, 406, 515, 406),
        '<g transform="translate(-545 418)">',
        *gains,
        "</g>",
    ]
    (out / "matching-compact.svg").write_text(svg(824, stacked, WIDTH // 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/readme")
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    matching_plot(out)
    routes = list(search_cases())
    animation(out / "encoders.gif", routes)
    animation(out / "encoders-compact.gif", routes, compact=True)
    animation(out / "tasks.gif", fixed_cases("single", 246))
    animation(out / "goals.gif", fixed_cases("retarget", 77))


if __name__ == "__main__":
    main()
