import importlib.util
from pathlib import Path

import numpy as np
import pytest

from AceCG.analysis import henm_validation
from AceCG.analysis.henm_validation import (
    HeteroENMValidationMetrics,
    component_aligned_rmsf,
    evaluate_henm_rmsf,
    select_henm_cutoff,
)


def _metric(pearson, nrmse, replica_nrmse):
    values = np.ones(3)
    return HeteroENMValidationMetrics(
        pearson=pearson,
        nrmse=nrmse,
        replica_nrmse=replica_nrmse,
        reference_rmsf=values,
        model_rmsf=values,
        replica_rmsf=(values,),
    )


def test_component_alignment_removes_independent_rigid_motion():
    base = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0], [6.0, 0.0, 0.0]]
    )
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    moved = base.copy()
    moved[:2] = base[:2] @ rotation + np.array([3.0, 4.0, 0.0])
    moved[2:] = base[2:] @ rotation + np.array([-2.0, 7.0, 0.0])
    frames = np.stack((base, moved), axis=0)
    rmsf = component_aligned_rmsf(
        frames, [np.array([0, 1]), np.array([2, 3])]
    )
    np.testing.assert_allclose(rmsf, 0.0, atol=1.0e-12)


def test_henm_metrics_identical_ensembles_pass():
    frames = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [2.2, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [1.8, 0.0, 0.0]],
        ]
    )
    rmsf = component_aligned_rmsf(frames, [np.arange(3)])
    metrics = evaluate_henm_rmsf(rmsf, [rmsf.copy()] * 3)
    assert metrics.pearson == 1.0
    assert metrics.nrmse == 0.0
    assert metrics.replica_nrmse == 0.0


def test_cutoff_selection_uses_smallest_pass_or_best_two_nrmse():
    passing = select_henm_cutoff(
        {
            25.0: _metric(0.91, 0.19, 0.09),
            30.0: _metric(0.95, 0.10, 0.05),
        }
    )
    assert passing.selected_cutoff == 25.0
    assert passing.passing_cutoffs == (25.0, 30.0)
    assert passing.extension_candidates == ()

    failing = select_henm_cutoff(
        {
            25.0: _metric(0.80, 0.40, 0.05),
            30.0: _metric(0.88, 0.25, 0.08),
            35.0: _metric(0.70, 0.30, 0.20),
        }
    )
    assert failing.selected_cutoff is None
    assert failing.extension_candidates == (30.0, 35.0)



def _stacked_rmsf(frames, components):
    """The pre-streaming formulation: stack, align per frame, two-pass RMSF."""
    aligned = np.empty_like(frames)
    for component in components:
        reference = frames[0, component]
        reference_center = reference.mean(axis=0)
        for index, frame in enumerate(frames):
            mobile = frame[component]
            centered = mobile - mobile.mean(axis=0)
            left, _, right = np.linalg.svd(centered.T @ (reference - reference_center))
            correction = np.eye(3)
            correction[-1, -1] = np.sign(np.linalg.det(left @ right))
            aligned[index, component] = centered @ (left @ correction @ right) + reference_center
    mean = aligned.mean(axis=0)
    return np.sqrt(np.mean(np.sum(np.square(aligned - mean), axis=2), axis=0))


def _random_rotation(generator):
    q, r = np.linalg.qr(generator.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q


@pytest.mark.parametrize("n_frames", [2, 3, 7, 9, 40])
def test_streamed_rmsf_equals_stacked_two_pass_rmsf(monkeypatch, n_frames):
    # A 3-frame block makes 7, 9 and 40 frames cross block boundaries.
    monkeypatch.setattr(henm_validation, "_FRAMES_PER_BLOCK", 3)
    generator = np.random.default_rng(13035 + n_frames)
    base = generator.uniform(-30.0, 30.0, size=(17, 3))
    components = [np.arange(0, 9), np.arange(9, 15), np.array([15, 16])]
    frames = np.empty((n_frames, 17, 3))
    for index in range(n_frames):
        noisy = base + generator.normal(scale=0.8, size=base.shape)
        for component in components:
            frames[index, component] = (
                noisy[component] @ _random_rotation(generator).T + generator.uniform(-50.0, 50.0, 3)
            )
    expected = _stacked_rmsf(frames, components)
    streamed = component_aligned_rmsf(iter(list(frames)), components)
    np.testing.assert_allclose(streamed, expected, rtol=1.0e-10, atol=1.0e-12)
    assert np.all(expected[:15] > 0.1)


def _validator():
    path = Path(__file__).resolve().parents[1] / "scripts" / "validate_henm_rmsf.py"
    spec = importlib.util.spec_from_file_location("validate_henm_rmsf", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_dump(path, frames, box, columns):
    lines = []
    for step, positions in enumerate(frames):
        lines += ["ITEM: TIMESTEP", str(step), "ITEM: NUMBER OF ATOMS", str(len(positions))]
        lines += ["ITEM: BOX BOUNDS pp pp pp"] + [f"0.0 {box}"] * 3
        lines.append(f"ITEM: ATOMS id type {columns}")
        lines += [
            f"{site + 1} {site + 1} {x:.8f} {y:.8f} {z:.8f}"
            for site, (x, y, z) in enumerate(positions)
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_replica_rmsf_reads_unwrapped_dumps_across_the_box_boundary(tmp_path):
    # A four-site network drifting through the x = 20 A face of the box. Its
    # unwrapped dump must give the RMSF of the same motion inside the box;
    # wrapped coordinates of that motion would tear the network apart.
    box = 20.0
    generator = np.random.default_rng(9504)
    base = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]])
    frames = (
        base
        + generator.normal(scale=0.3, size=(40, 4, 3))
        + np.column_stack((np.linspace(14.0, 26.0, 40), np.full(40, 8.0), np.full(40, 9.0)))[:, None, :]
    )
    assert frames[:, :, 0].min() < box < frames[:, :, 0].max()
    topology = tmp_path / "henm.data"
    topology.write_text(
        "test\n\n4 atoms\n4 atom types\n\n"
        f"0.0 {box} xlo xhi\n0.0 {box} ylo yhi\n0.0 {box} zlo zhi\n\n"
        "Masses\n\n1 1.0\n2 1.0\n3 1.0\n4 1.0\n\nAtoms # full\n\n"
        + "".join(f"{site + 1} 1 {site + 1} 0.0 {x} {y} {z}\n" for site, (x, y, z) in enumerate(frames[0])),
        encoding="utf-8",
    )
    components = [np.arange(4)]
    crossing, inside, wrapped = (tmp_path / f"{name}.lammpstrj" for name in ("crossing", "inside", "wrapped"))
    _write_dump(crossing, frames, box, "xu yu zu")
    _write_dump(inside, frames - np.array([10.0, 0.0, 0.0]), box, "xu yu zu")
    _write_dump(wrapped, np.mod(frames, box), box, "x y z")
    validator = _validator()
    expected = component_aligned_rmsf(frames, components)
    np.testing.assert_allclose(validator.replica_rmsf(crossing, topology, components), expected, atol=1.0e-5)
    np.testing.assert_allclose(validator.replica_rmsf(inside, topology, components), expected, atol=1.0e-5)
    assert np.max(np.abs(component_aligned_rmsf(np.mod(frames, box), components) - expected)) > 1.0
    with pytest.raises(ValueError, match="convention"):
        validator.replica_rmsf(wrapped, topology, components)
