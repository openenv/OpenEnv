# SPDX-License-Identifier: BSD-3-Clause

"""Generated review tasks: two-way (punching) shear in a flat plate.

Each task gives a reviewer a slab designer's punching shear check, written
to ACI 318-19 in SI units, and asks whether the check and its conclusion
are right. The answer key is computed here, so the family yields as many
tasks as needed, each with a known key.

Most submitted checks carry one error that engineers and language models
both make in practice:

- ``omit_lambda_s``: the size effect factor of Eq. (22.5.5.1.3), new in
  two-way shear in the 2019 edition, is left out of vc.
- ``interior_alpha_s``: alpha_s = 40, the interior-column value, is used at
  an edge or corner column (Sec. 22.6.5.3).
- ``no_gamma_v``: the share of the unbalanced moment carried by eccentric
  shear (Sec. 8.4.4.2) is left out of vu.

Expressions (ACI 318-19, SI, as converted in its Appendix C):

- ``lambda_s = sqrt(2 / (1 + 0.004 d)) <= 1`` with d in mm, Eq. (22.5.5.1.3)
- vc is the least of ``0.33``, ``0.17 (1 + 2 / beta)`` and
  ``0.083 (2 + alpha_s d / bo)`` times ``lambda_s lambda sqrt(f'c)``,
  Table 22.6.5.2, with sqrt(f'c) not more than 8.3 MPa (Sec. 22.6.3.1)
- ``gamma_f = 1 / (1 + (2/3) sqrt(b1 / b2))``, Eq. (8.4.2.2.2), and
  ``gamma_v = 1 - gamma_f``, Eq. (8.4.4.2.2)
- for an interior column, ``Jc = d b1^3 / 6 + b1 d^3 / 6 + d b2 b1^2 / 2``
  (R8.4.4.2.3) and ``vu = Vu / (bo d) + gamma_v Msc (b1 / 2) / Jc``
- phi = 0.75 for shear, Table 21.2.1

The SI coefficient 0.17 of expression (b) is 2.4 percent above the
inch-pound one converted exactly, so vc and phi vc are checked to 3 percent.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

PHI_SHEAR = 0.75
ALPHA_S = {"interior": 40.0, "edge": 30.0, "corner": 20.0}
SQRT_FC_LIMIT_MPA = 8.3
FLAWS = ("none", "omit_lambda_s", "interior_alpha_s", "no_gamma_v")

ANSWER_FORMAT = {
    "bo_mm": "number, perimeter of the critical section",
    "lambda_s": "number, size effect factor used in vc",
    "governing_expression": '"a", "b" or "c" of Table 22.6.5.2',
    "vc_MPa": "number",
    "phi_vc_MPa": "number",
    "vu_MPa": "number, maximum factored shear stress on the critical section",
    "adequate": "true or false, whether the slab is adequate in punching shear",
    "submittal_correct": "true or false, whether the submitted check and its conclusion are correct",
}


def lambda_s(d: float) -> float:
    """Size effect factor of Eq. (22.5.5.1.3), d in mm."""
    return min(1.0, math.sqrt(2.0 / (1.0 + 0.004 * d)))


def critical_perimeter(location: str, c1: float, c2: float, d: float) -> float:
    """Perimeter bo of the critical section at d/2 from the column faces.

    For an edge column the c2 face is on the slab edge; for a corner column
    both outer faces are on slab edges. Columns are flush with the edges.
    """
    if location == "interior":
        return 2.0 * (c1 + d) + 2.0 * (c2 + d)
    if location == "edge":
        return 2.0 * (c1 + d / 2.0) + (c2 + d)
    if location == "corner":
        return (c1 + d / 2.0) + (c2 + d / 2.0)
    raise ValueError(f"unknown column location {location!r}")


def vc_coefficients(
    beta: float, alpha_s: float, d: float, bo: float
) -> Dict[str, float]:
    """Coefficients on lambda_s lambda sqrt(f'c) of Table 22.6.5.2, SI."""
    return {
        "a": 0.33,
        "b": 0.17 * (1.0 + 2.0 / beta),
        "c": 0.083 * (2.0 + alpha_s * d / bo),
    }


def vc_two_way(
    fc: float,
    d: float,
    bo: float,
    beta: float,
    alpha_s: float,
    use_lambda_s: bool = True,
    lam: float = 1.0,
) -> Tuple[float, str]:
    """Return vc in MPa and the governing expression of Table 22.6.5.2."""
    coefficients = vc_coefficients(beta, alpha_s, d, bo)
    governing = min(coefficients, key=coefficients.get)
    factor = lambda_s(d) if use_lambda_s else 1.0
    root = min(math.sqrt(fc), SQRT_FC_LIMIT_MPA)
    return coefficients[governing] * factor * lam * root, governing


def gamma_v(b1: float, b2: float) -> float:
    """Fraction of Msc transferred by eccentricity of shear."""
    return 1.0 - 1.0 / (1.0 + (2.0 / 3.0) * math.sqrt(b1 / b2))


def jc_interior(b1: float, b2: float, d: float) -> float:
    """Jc of an interior critical section about its centroidal axis (R8.4.4.2.3)."""
    return d * b1**3 / 6.0 + b1 * d**3 / 6.0 + d * b2 * b1**2 / 2.0


def shear_stress(
    location: str,
    c1: float,
    c2: float,
    d: float,
    vu_kn: float,
    msc_knm: float,
    include_moment: bool = True,
    bo: Optional[float] = None,
) -> float:
    """Maximum factored shear stress vu in MPa."""
    bo = critical_perimeter(location, c1, c2, d) if bo is None else bo
    stress = vu_kn * 1e3 / (bo * d)
    if include_moment and msc_knm:
        if location != "interior":
            raise ValueError("moment transfer is generated for interior columns only")
        b1, b2 = c1 + d, c2 + d
        stress += gamma_v(b1, b2) * msc_knm * 1e6 * (b1 / 2.0) / jc_interior(b1, b2, d)
    return stress


def _round_sig(value: float, digits: int = 3) -> float:
    if value == 0:
        return 0.0
    return round(value, digits - 1 - int(math.floor(math.log10(abs(value)))))


def _evaluate(params: Dict[str, Any], flaw: str = "none") -> Dict[str, Any]:
    """Compute a check as written correctly, or with one error."""
    location = params["location"]
    c1, c2, d, fc = params["c1"], params["c2"], params["d"], params["fc"]
    beta = max(c1, c2) / min(c1, c2)
    bo = critical_perimeter(location, c1, c2, d)
    alpha = ALPHA_S["interior"] if flaw == "interior_alpha_s" else ALPHA_S[location]
    use_ls = flaw != "omit_lambda_s"
    vc, governing = vc_two_way(fc, d, bo, beta, alpha, use_lambda_s=use_ls)
    vu = shear_stress(
        location,
        c1,
        c2,
        d,
        params["vu_kn"],
        params["msc_knm"],
        include_moment=flaw != "no_gamma_v",
    )
    return {
        "bo_mm": bo,
        "lambda_s": lambda_s(d) if use_ls else 1.0,
        "governing_expression": governing,
        "vc_MPa": vc,
        "phi_vc_MPa": PHI_SHEAR * vc,
        "vu_MPa": vu,
        "adequate": vu <= PHI_SHEAR * vc,
    }


def _near_tie(params: Dict[str, Any]) -> bool:
    """True if two expressions of Table 22.6.5.2 are within 3 percent."""
    c1, c2, d = params["c1"], params["c2"], params["d"]
    beta = max(c1, c2) / min(c1, c2)
    bo = critical_perimeter(params["location"], c1, c2, d)
    values = sorted(vc_coefficients(beta, ALPHA_S[params["location"]], d, bo).values())
    return values[1] / values[0] < 1.03


def _flaw_matters(params: Dict[str, Any], flaw: str) -> bool:
    """True if the error moves vc or vu by more than 3 percent."""
    if flaw == "none":
        return True
    right, wrong = _evaluate(params), _evaluate(params, flaw)
    return any(
        abs(wrong[key] / right[key] - 1.0) > 0.03 for key in ("vc_MPa", "vu_MPa")
    )


def _sample_geometry(rng: random.Random, flaw: str) -> Dict[str, Any]:
    """Draw a column and a slab, leaning towards cases where ``flaw`` matters."""
    if flaw == "interior_alpha_s":
        # alpha_s only matters where expression (c) governs: large columns on
        # thin slabs, at edge and corner columns.
        location = rng.choice(["edge", "corner"])
        c1 = rng.choice([500, 600, 750, 900])
        c2 = rng.choice([600, 750, 900, 1200])
        d = rng.choice([150, 160, 180, 200])
    else:
        location = (
            "interior"
            if flaw == "no_gamma_v"
            else rng.choice(["interior", "interior", "edge", "corner"])
        )
        c1 = rng.choice([300, 350, 400, 450, 500, 600])
        c2 = rng.choice([300, 350, 400, 450, 500, 600, 750, 900, 1200])
        d = rng.choice(
            [280, 300, 330, 360]
            if flaw == "omit_lambda_s"
            else [160, 180, 200, 220, 240, 260, 280, 300, 330, 360]
        )
    fc = rng.choice([25, 28, 30, 32, 35, 40, 45])
    return {"location": location, "c1": c1, "c2": c2, "d": d, "fc": fc}


def generate_params(
    rng: random.Random, flaw: Optional[str] = None
) -> Tuple[Dict[str, Any], str]:
    """Draw a column, a slab and loads with a clear verdict.

    Without ``flaw``, a quarter of the tasks have a correct submittal and the
    rest one of the errors in ``FLAWS``. The factored shear is chosen so that
    vu / (phi vc) is between 0.70 and 0.94, or between 1.06 and 1.30, so the
    right verdict never depends on rounding. Half of the submittals with an
    error conclude "adequate" for a slab that is not, and about half of all
    slabs are adequate. An error is kept only
    if it moves vc or vu by more than 3 percent.
    """
    if flaw is None:
        flaw = rng.choice(FLAWS)
    if flaw not in FLAWS:
        raise ValueError(f"unknown flaw {flaw!r}; choose from {FLAWS}")
    want_unsafe = flaw != "none" and rng.random() < 0.5
    for _ in range(5000):
        params = _sample_geometry(rng, flaw)
        if _near_tie(params):
            continue
        location, c1, c2, d = (
            params["location"],
            params["c1"],
            params["c2"],
            params["d"],
        )
        bo = critical_perimeter(location, c1, c2, d)
        beta = max(c1, c2) / min(c1, c2)
        vc, _ = vc_two_way(params["fc"], d, bo, beta, ALPHA_S[location])
        if want_unsafe:
            ratio = rng.uniform(1.06, 1.20)
        elif rng.random() < 0.8:
            # Mostly adequate here, so that about half of all slabs are.
            ratio = rng.uniform(0.70, 0.94)
        else:
            ratio = rng.uniform(1.06, 1.30)
        target = ratio * PHI_SHEAR * vc  # vu in MPa
        # At interior columns, often add an unbalanced moment whose stress is
        # 10 to 35 percent of the direct shear stress Vu / (bo d).
        with_moment = flaw == "no_gamma_v" or (
            location == "interior" and rng.random() < 0.6
        )
        share = rng.uniform(0.10, 0.35) if with_moment else 0.0
        direct = target / (1.0 + share)
        params["vu_kn"] = round(direct * bo * d / 1e3)
        params["msc_knm"] = 0.0
        if share:
            b1, b2 = c1 + d, c2 + d
            mpa_per_knm = gamma_v(b1, b2) * 1e6 * (b1 / 2.0) / jc_interior(b1, b2, d)
            params["msc_knm"] = round(share * direct / mpa_per_knm, 1)
        right = _evaluate(params)
        actual = right["vu_MPa"] / right["phi_vc_MPa"]
        if not (0.70 <= actual <= 0.94 or 1.06 <= actual <= 1.30):
            continue
        if not _flaw_matters(params, flaw):
            continue
        if want_unsafe:
            submitted = _evaluate(params, flaw)
            if right["adequate"] or not submitted["adequate"]:
                continue
        return params, flaw
    raise RuntimeError(f"could not draw a punching shear task with flaw {flaw!r}")


def _describe_column(params: Dict[str, Any]) -> str:
    c1, c2 = params["c1"], params["c2"]
    if params["location"] == "interior":
        return f"an interior column, {c1} mm (c1) by {c2} mm (c2)"
    if params["location"] == "edge":
        return (
            f"an edge column, {c1} mm (c1, perpendicular to the slab edge) by "
            f"{c2} mm (c2, along the slab edge); the slab edge is flush with "
            "the outer face of the column"
        )
    return (
        f"a corner column, {c1} mm (c1) by {c2} mm (c2); both slab edges are "
        "flush with the outer faces of the column"
    )


def _verdict_text(adequate: bool) -> str:
    return (
        "vu <= phi vc, slab adequate in punching shear"
        if adequate
        else ("vu > phi vc, slab not adequate in punching shear")
    )


def build_prompt(params: Dict[str, Any], submitted: Dict[str, Any]) -> str:
    moment = (
        f"The unbalanced moment transferred between the slab and the column is "
        f"Msc = {params['msc_knm']} kN·m, about the axis parallel to the c2 "
        "faces (span direction along c1). Take gamma_f from Eq. (8.4.2.2.2) "
        "without the modifications of Sec. 8.4.2.2.4."
        if params["msc_knm"]
        else "There is no unbalanced moment to transfer for this load case."
        if params["location"] == "interior"
        else "Moment transfer is covered by a separate calculation: this "
        "submittal, and your review, cover the direct shear Vu only."
    )
    lines = [
        "You are reviewing a punching shear check that a slab designer has "
        "submitted for a two-way flat plate without shear reinforcement. The "
        "design code is ACI 318-19, in SI units. The concrete is normalweight "
        "(lambda = 1.0).",
        "",
        f"The column is {_describe_column(params)}. The average effective depth "
        f"of the slab is d = {params['d']} mm and f'c = {params['fc']} MPa. The "
        f"factored shear transferred to the column is Vu = {params['vu_kn']} kN. "
        + moment,
        "",
        "Submitted check, as received:",
        f"- bo = {_round_sig(submitted['bo_mm'], 4):g} mm",
        f"- lambda_s = {submitted['lambda_s']:.3f}",
        f"- vc = {_round_sig(submitted['vc_MPa']):g} MPa, from expression "
        f"({submitted['governing_expression']}) of Table 22.6.5.2",
        f"- phi vc = {_round_sig(submitted['phi_vc_MPa']):g} MPa, with phi = 0.75",
        f"- vu = {_round_sig(submitted['vu_MPa']):g} MPa",
        f"- Conclusion: {_verdict_text(submitted['adequate'])}",
        "",
        "Check the submittal. Use the critical section at d/2 from the column "
        "faces, with straight sides, and phi = 0.75.",
    ]
    return "\n".join(lines)


def build_checks(key: Dict[str, Any], submittal_correct: bool) -> List[Dict[str, Any]]:
    return [
        {
            "field": "bo_mm",
            "type": "number",
            "expected": round(key["bo_mm"], 1),
            "tol_rel": 0.01,
        },
        {
            "field": "lambda_s",
            "type": "number",
            "expected": round(key["lambda_s"], 3),
            "tol_abs": 0.01,
        },
        {
            "field": "governing_expression",
            "type": "choice",
            "expected": key["governing_expression"],
        },
        {
            "field": "vc_MPa",
            "type": "number",
            "expected": round(key["vc_MPa"], 3),
            "tol_rel": 0.03,
        },
        {
            "field": "phi_vc_MPa",
            "type": "number",
            "expected": round(key["phi_vc_MPa"], 3),
            "tol_rel": 0.03,
        },
        {
            "field": "vu_MPa",
            "type": "number",
            "expected": round(key["vu_MPa"], 3),
            "tol_rel": 0.02,
        },
        {
            "field": "adequate",
            "type": "bool",
            "expected": bool(key["adequate"]),
            "critical": True,
        },
        {"field": "submittal_correct", "type": "bool", "expected": submittal_correct},
    ]


def generate_task(rng: random.Random, flaw: Optional[str] = None) -> Dict[str, Any]:
    """Return one generated review task in the environment's task format."""
    params, flaw = generate_params(rng, flaw)
    key = _evaluate(params)
    submitted = _evaluate(params, flaw)
    submittal_correct = flaw == "none"
    notes = (
        f"bo = {key['bo_mm']:.0f} mm, lambda_s = {key['lambda_s']:.3f}, vc = "
        f"{key['vc_MPa']:.3f} MPa from ({key['governing_expression']}), phi vc = "
        f"{key['phi_vc_MPa']:.3f} MPa, vu = {key['vu_MPa']:.3f} MPa, adequate = "
        f"{key['adequate']}. Error in the submittal: {flaw}."
    )
    task_id = (
        f"punching-{params['location']}-{params['c1']}x{params['c2']}-d{params['d']}"
        f"-fc{params['fc']}-v{params['vu_kn']}-m{params['msc_knm']:g}-{flaw}"
    )
    return {
        "id": task_id,
        "family": "punching_shear",
        "title": "Two-way shear check of a flat plate at a column (ACI 318-19, SI)",
        "prompt": build_prompt(params, submitted),
        "answer_format": dict(ANSWER_FORMAT),
        "checks": build_checks(key, submittal_correct),
        "expert_notes": notes,
        "params": dict(params, flaw=flaw),
        "source": "generated",
    }
