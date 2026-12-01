"""Refresh fitted numbers while retaining the authored TeX figures.

Run without arguments to update figures.tex, or use --check to verify it
without writing. Check mode exits with 0 for current figures, 1 when a refresh
is needed and 2 for invalid or stale inputs. No simulations run here.

Only coordinate payloads, the starting-view marker and response-axis limits
in figmech, and the bar widths and percentages in figconcept, may change.
All other bytes are retained. The source fits must have passed the published
numerical checks, and figure_data must name the exact balanced fit file hash.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

from scipy.stats import norm


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "paper" / "figures.tex"
ESTIMATOR = "conditional_population_moments_v1"
VARIANTS = ("balanced", "register", "register_trend")
PARAMETERS = ("mu_b", "s_b", "eta", "sig_p", "v", "sig_r", "c_s")
GENERATIONS = 7
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
PLOT = re.compile(
    r"\\addplot\[(?P<style>[^\]]*)\]\s*coordinates\s*\{(?P<data>[^{}]*)\}"
)
POINT = re.compile(rf"\(\s*({NUMBER})\s*,\s*({NUMBER})\s*\)")
OBSERVATION = re.compile(
    rf"\(\s*({NUMBER})\s*,\s*({NUMBER})\s*\)\s*\+-\s*"
    rf"\(\s*0\s*,\s*({NUMBER})\s*\)"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, name):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value), f"{name} must be a finite number")
    return float(value)


def vector(value, length, name, lower=None, upper=None):
    require(isinstance(value, list) and len(value) == length,
            f"{name} must contain {length} values")
    values = [finite(v, name) for v in value]
    require(lower is None or min(values) >= lower, f"{name} is below {lower}")
    require(upper is None or max(values) <= upper, f"{name} is above {upper}")
    return values


def read_json(path, snapshots):
    raw = path.read_bytes()
    snapshots[path] = raw
    return json.loads(raw)


def load_inputs(results_dir=RESULTS):
    """Validate complete input snapshots before preparing any TeX edits."""
    results_dir = Path(results_dir).resolve()
    snapshots = {}
    targets = read_json(results_dir / "targets.json", snapshots)["3adj"]
    target_sha = hashlib.sha256(json.dumps(
        targets, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()
    fits = {}
    for variant in VARIANTS:
        path = results_dir / f"fit_s3adj_{variant}_lag.json"
        fit = read_json(path, snapshots)
        require(fit.get("study") == "3adj" and fit.get("variant") == variant
                and fit.get("use_lag") is True
                and fit.get("generations") == GENERATIONS
                and fit.get("diagnostic_prev") == 0.05,
                f"{path.name} has incompatible model or study settings")
        objective = fit.get("objective", {})
        require(objective.get("estimator") == ESTIMATOR
                and fit.get("simulation_check", {}).get("estimator") == ESTIMATOR,
                f"{path.name} is not a checked conditional-moment fit")
        require(objective.get("target_sha256") == target_sha
                and fit.get("target_sha256") == target_sha,
                f"{path.name} is stale against the current adjusted targets")
        require(bool(fit.get("numerical_checks")), f"{path.name} has no numerical assessment")
        directory = results_dir / "fitting_stability" / "3adj" / variant
        assessment = read_json(directory / "assessment.json", snapshots)
        require(assessment.get("adequate_search_agreement") is True
                and assessment.get("adequate_monte_carlo_precision") is True,
                f"{path.name} has not passed the recorded numerical checks")
        require(assessment.get("estimator") == ESTIMATOR
                and assessment.get("target_sha256") == target_sha
                and assessment.get("study") == "3adj" and assessment.get("variant") == variant
                and assessment.get("diagnostic_prev") == 0.05,
                f"{path.name} has a mismatched numerical assessment")
        selected_name = Path(assessment["selected_search"]).name
        require(re.fullmatch(r"search_\d+(?:_chains\d+_sim\d+)?(?:_extended\d+)?\.json", selected_name) is not None,
                f"{path.name} has an unexpected selected-search filename")
        selected = read_json(directory / selected_name, snapshots)
        require(fit.get("params") == selected.get("params"),
                f"{path.name} no longer contains the assessed parameter estimates")
        source_sha = selected.get("specification", {}).get("code_sha256")
        require(isinstance(source_sha, str) and len(source_sha) == 64
                and fit.get("source_sha256") == source_sha,
                f"{path.name} differs from the assessed source provenance")
        parameter_names = PARAMETERS + (() if variant == "balanced" else ("b_lay",))
        if variant == "register_trend":
            parameter_names += ("trend",)
        for key in parameter_names:
            finite(fit.get("params", {}).get(key), f"{path.name} parameter {key}")
        for key in "VSP":
            vector(fit.get("pred", {}).get(key + "_mean"), GENERATIONS,
                   f"{path.name} {key} predictions",
                   None if key == "P" else 0, None if key == "P" else 1)
        fits[variant] = fit

    data = read_json(results_dir / "figure_data.json", snapshots)
    provenance = data.get("prediction_provenance", {})
    fit_path = results_dir / "fit_s3adj_balanced_lag.json"
    require(provenance.get("fit_file") == fit_path.name
            and provenance.get("fit_sha256") == hashlib.sha256(snapshots[fit_path]).hexdigest(),
            "figure_data.json is stale or missing its balanced-fit hash")
    require(provenance.get("fit_estimator") == ESTIMATOR
            and provenance.get("target_sha256") == target_sha
            and provenance.get("study") == "3adj"
            and provenance.get("variant") == "balanced"
            and provenance.get("diagnostic_prev") == 0.05
            and provenance.get("params") == fits["balanced"]["params"],
            "figure_data.json has inconsistent prediction provenance")
    boundary = provenance.get("boundary_distribution", {})
    bands = provenance.get("simulation_bands", {})
    require(boundary.get("generations") == GENERATIONS and boundary.get("n") == 10
            and boundary.get("chains") == 20000
            and bands.get("generations") == GENERATIONS and bands.get("n") == 10
            and bands.get("experiments") == 400 and bands.get("chains_per_experiment") == 220
            and bands.get("sampled_responses") is True
            and bands.get("parameter_uncertainty_included") is False,
            "figure_data.json does not match the described figure simulations")
    validate_data(data, targets)
    return data, fits, targets, snapshots


def validate_data(data, targets):
    ridge = data.get("ridge", {})
    x = ridge.get("x", [])
    require(isinstance(x, list) and len(x) >= 2, "ridge.x needs at least two grid points")
    x = vector(x, len(x), "ridge.x", 0, 1)
    require(all(a < b for a, b in zip(x, x[1:])), "ridge.x must increase")
    densities = ridge.get("dens", [])
    require(isinstance(densities, list) and len(densities) == GENERATIONS,
            "The ridge plot needs seven generation distributions")
    for i, density in enumerate(densities):
        vector(density, len(x), f"ridge.dens[{i}]", 0)
    vector(ridge.get("prior"), len(x), "ridge.prior", 0)
    means = vector(ridge.get("mean"), GENERATIONS, "ridge.mean", 0, 1)
    require(max(means[:5]) <= 0.5, "Concept bars exceed the authored full-bar scale of 50%")
    for key in "VSP":
        quantiles = data.get("band", {}).get(key, {})
        values = [vector(quantiles.get(q), GENERATIONS, f"band.{key}.{q}",
                         None if key == "P" else 0, None if key == "P" else 1)
                  for q in ("5", "25", "50", "75", "95")]
        require(all(all(a <= b for a, b in zip(column, column[1:]))
                    for column in zip(*values)), f"band.{key} quantiles are out of order")
        vector(targets.get(key + "_mean"), GENERATIONS, f"targets.{key}_mean")
        vector(targets.get(key + "_se"), GENERATIONS, f"targets.{key}_se", 0)


def apply_edits(text, edits):
    """Replace disjoint character spans without touching their surroundings."""
    last = len(text)
    for start, end, replacement in sorted(edits, reverse=True):
        require(0 <= start <= end <= last, "Overlapping or invalid TeX replacements")
        text = text[:start] + replacement + text[end:]
        last = start
    return text


def escaped(text, position):
    start = position
    while start > 0 and text[start - 1] == "\\":
        start -= 1
    return (position - start) % 2 == 1


def group_end(text, start, opening="{", closing="}"):
    require(text[start] == opening, "Expected a TeX group")
    depth, position = 0, start
    while position < len(text):
        char = text[position]
        if char == "%" and not escaped(text, position):
            newline = text.find("\n", position)
            position = len(text) if newline < 0 else newline + 1
            continue
        if not escaped(text, position):
            if char == opening:
                depth += 1
            elif char == closing:
                depth -= 1
                if depth == 0:
                    return position + 1
        position += 1
    raise ValueError("Unclosed TeX group")


def macro_span(text, name):
    matches = list(re.finditer(r"\\newcommand\{\\" + re.escape(name) + r"\}\s*\{", text))
    require(len(matches) == 1, f"Expected exactly one {name} macro")
    match = matches[0]
    return match.start(), group_end(text, match.end() - 1)


def one_match(pattern, text, label):
    matches = list(re.finditer(pattern, text))
    require(len(matches) == 1, f"Expected exactly one {label}")
    return matches[0]


def axis_option(panel, name):
    header = one_match(r"\\nextgroupplot\[", panel, "panel header")
    end = group_end(panel, header.end() - 1, "[", "]")
    match = one_match(rf"(?<!\w){name}\s*=\s*(?P<value>{NUMBER})", panel[:end], name)
    return match.span("value"), float(match.group("value"))


def coordinates(xs, ys):
    return " ".join(f"({x:.8g},{y:.8g})" for x, y in zip(xs, ys))


def refresh_ridges(panel, data, balanced):
    plots = list(PLOT.finditer(panel))
    require(len(plots) == 8, "Expected seven ridges and one prior ridge")
    (_, xmin), (_, xmax) = axis_option(panel, "xmin"), axis_option(panel, "xmax")
    ridge = data["ridge"]
    xs = [100 * value for value in ridge["x"]]
    require(xs[0] <= xmin < xmax <= xs[-1], "The ridge grid does not cover the authored axis")
    densities = list(reversed(ridge["dens"])) + [ridge["prior"]]
    top = max(max(row) for row in densities)
    require(top > 0, "All ridge densities are zero")
    scale = 1.45 / top
    edits = []
    for plot, y0, density in zip(plots, range(7, -1, -1), densities):
        old = plot.group("data")
        points = list(POINT.finditer(old))
        require(len(points) >= 2 and not POINT.sub("", old).strip(), "Malformed ridge coordinates")
        require(float(points[0].group(1)) == xmin and float(points[-1].group(1)) == xmax
                and float(points[0].group(2)) == y0 and float(points[-1].group(2)) == y0,
                "The authored ridge order or baselines changed")
        selected = [(x, y0 + scale * d) for x, d in zip(xs, density) if xmin <= x <= xmax]
        points = [(xmin, y0)] + selected + [(xmax, y0)]
        payload = coordinates(*zip(*points))
        edits.append((*plot.span("data"), payload))
    marker = one_match(
        rf"\\draw\[[^\]]*\bdashed\b[^\]]*\]\s*"
        rf"\(axis cs:(?P<x1>{NUMBER}),{NUMBER}\)\s*--\s*"
        rf"\(axis cs:(?P<x2>{NUMBER}),{NUMBER}\)", panel, "dashed starting-view marker")
    label = one_match(
        rf"\\node\[[^\]]*\]\s*at\s*\(axis cs:(?P<x>{NUMBER}),{NUMBER}\)"
        r"\s*\{initial views\}", panel, "starting-view label")
    # This is breadth at the mean cutoff, not mean or sampled-median breadth.
    position = repr(100 * float(norm.sf(balanced["params"]["mu_b"])))
    edits.extend([(*marker.span("x1"), position), (*marker.span("x2"), position),
                  (*label.span("x"), position)])
    return apply_edits(panel, edits)


def refresh_response(panel, key, data, fits, targets):
    plots = list(PLOT.finditer(panel))
    styles = ("fill=cA!13", "fill=cA!32", "cB,dashed", "cD,densely dotted", "only marks")
    require(len(plots) == len(styles)
            and all(style in plot.group("style") for style, plot in zip(styles, plots)),
            f"The authored {key} panel plot order changed")
    scale = 1 if key == "P" else 100
    generations = list(range(1, GENERATIONS + 1))
    observed = plots[-1].group("data")
    points = list(OBSERVATION.finditer(observed))
    require(len(points) == GENERATIONS and not OBSERVATION.sub("", observed).strip(),
            f"Malformed observed {key} coordinates")
    means = [scale * v for v in targets[key + "_mean"]]
    errors = [1.96 * scale * v for v in targets[key + "_se"]]
    for i, (point, mean, error) in enumerate(zip(points, means, errors), 1):
        require(float(point.group(1)) == i and float(point.group(2)) == float(f"{mean:.3g}")
                and float(point.group(3)) == float(f"{error:.3g}"),
                f"Observed {key} points do not match current targets. Refresh them separately")
    band = data["band"][key]
    payloads = []
    for high, low in (("95", "5"), ("75", "25")):
        values = [scale * v for v in band[high]] + [scale * v for v in reversed(band[low])]
        payloads.append(coordinates(generations + generations[::-1], values))
    curves = [[scale * v for v in fits[variant]["pred"][key + "_mean"]]
              for variant in ("register", "register_trend")]
    payloads.extend(coordinates(generations, values) for values in curves)
    edits = [(*plot.span("data"), payload) for plot, payload in zip(plots[:4], payloads)]
    lo = min([m - e for m, e in zip(means, errors)]
             + [scale * v for v in band["5"]] + curves[0] + curves[1])
    hi = max([m + e for m, e in zip(means, errors)]
             + [scale * v for v in band["95"]] + curves[0] + curves[1])
    pad = 0.06 * max(hi - lo, 1e-6)
    for name, value in (("ymin", lo - pad), ("ymax", hi + pad)):
        span, _ = axis_option(panel, name)
        edits.append((*span, f"{value:.8g}"))
    return apply_edits(panel, edits)


def refresh_mechanism(text, data, fits, targets):
    starts = [match.start() for match in re.finditer(r"\\nextgroupplot\[", text)]
    require(len(starts) == 4, "figmech must contain its four authored panels")
    stops = starts[1:] + [len(text)]
    panels = [text[start:stop] for start, stop in zip(starts, stops)]
    updated = [refresh_ridges(panels[0], data, fits["balanced"])]
    updated.extend(refresh_response(panel, key, data, fits, targets)
                   for panel, key in zip(panels[1:], "VSP"))
    return text[:starts[0]] + "".join(updated)


def refresh_concept(text, data, balanced):
    loop = one_match(r"\\foreach\s+\\i/\\x/\\w/\\l\s+in\s*\{(?P<bars>[^{}]*)\}",
                     text, "conceptual chain bar list")
    rows = loop.group("bars").split(",")
    require(len(rows) == 6, "The conceptual chain needs the reference and five readers")
    breadths = [balanced["diagnostic_prev"]] + data["ridge"]["mean"][:5]
    updated = []
    for i, (row, breadth) in enumerate(zip(rows, breadths)):
        match = re.fullmatch(
            rf"\s*(?P<i>\d+)\s*/\s*{NUMBER}\s*/\s*(?P<width>{NUMBER})"
            rf"\s*/\s*(?P<label>{NUMBER})\s*", row)
        require(match is not None and int(match.group("i")) == i,
                "The conceptual chain bar order changed")
        updated.append(apply_edits(row, [(*match.span("width"), f"{2 * breadth:.8f}"),
                                        (*match.span("label"), f"{100 * breadth:.0f}")]))
    return apply_edits(text, [(*loop.span("bars"), ",".join(updated))])


def refreshed_text(text, data, fits, targets):
    """Return the figure text after replacing only the permitted data spans."""
    edits = []
    start, end = macro_span(text, "figmech")
    edits.append((start, end, refresh_mechanism(text[start:end], data, fits, targets)))
    start, end = macro_span(text, "figconcept")
    edits.append((start, end, refresh_concept(text[start:end], data, fits["balanced"])))
    return apply_edits(text, edits)


def refresh(figures=FIGURES, results_dir=RESULTS, check=False):
    """Check or atomically update a figure file using unchanged input snapshots."""
    figures = Path(figures).resolve()
    original = figures.read_bytes()
    data, fits, targets, snapshots = load_inputs(results_dir)
    output = refreshed_text(original.decode("utf-8"), data, fits, targets).encode("utf-8")
    snapshots[figures] = original

    def unchanged():
        for path, before in snapshots.items():
            require(path.read_bytes() == before, f"{path} changed during the refresh. Try again")

    unchanged()
    if output == original:
        return False
    if check:
        return True
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=figures.parent, prefix=figures.name + ".", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(output)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, figures.stat().st_mode)
        unchanged()
        os.replace(temporary, figures)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    parser.add_argument("--check", action="store_true", help="validate without writing")
    args = parser.parse_args(argv)
    try:
        changed = refresh(args.figures, args.results_dir, args.check)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Cannot refresh fitted figures. {error}")
        return 2
    if args.check:
        print("Fitted figure data need a refresh" if changed else "Fitted figure data are current")
        return int(changed)
    print(f"Updated {args.figures}" if changed else f"Already current {args.figures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
