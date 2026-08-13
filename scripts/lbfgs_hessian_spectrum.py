"""Is the point L-BFGS stopped at a minimum? The Hessian spectrum of the last
iterates of ``cpimlp-64x3-175W-lbfgs-warm-20260730-155147`` answers it.

That run warm-started from the 20 000-step Adam checkpoint and descended the same
PINN objective with L-BFGS on a batch drawn once and frozen -- so, unlike every
Adam run here, it descends *one fixed function* of the 8 705 parameters, and the
question "is this a local minimum" is a question about a definite Hessian rather
than about an expectation over resampled batches. It is asked here in the only
way that settles it: build the Hessian and look at every eigenvalue. A minimum
has all of them positive; one negative eigenvalue means the run stalled on a
saddle, and the direction it could still have descended in is that eigenvector.

**The last iterates are not in the checkpoint, so the run is replayed.**
``BestCheckpoint`` keeps the weights with the lowest validation RMSE, and on this
run that was *iteration 1* (4.113 K) -- L-BFGS drove the training objective down
and the validation error up from the first step, so the file in
``checkpoints/cpimlp/`` holds the first iterate and not the last. The trajectory
is therefore reproduced from the Adam checkpoint with the run's own
hyperparameters (``HYPERPARAMS.md`` R13-R22: lbfgs, lr 1.0, 500 steps,
4096/2048/1024, history 100, max_iter 20) and the iterates are taken from the
replay. What the replay reproduces is checked rather than assumed: pass
``--run-dir`` and the objective and validation RMSE it lands on are compared with
the values the original run wrote to TensorBoard. The agreement is exact -- the
frozen objective comes out at 2.570360265963245e-06 against the same sixteen
digits in the event file -- and it is exact only because of the one pass
``replay`` documents below. Drop that pass and the last bits of the very first
line search differ; 111 line-searched steps amplify it into a 0.5 % difference in
the frozen objective and two fewer accepted iterates. Reproducing a chaotic
trajectory is all-or-nothing, so the check is worth reading as a binary.

**What counts as a step.** The training loop calls ``optimizer.step`` 500 times
and each call runs up to ``max_iter=20`` L-BFGS iterations, so the run's "500
steps" are up to 10 000 quasi-Newton updates. The iterates recorded here are the
inner ones -- every update the line search accepted, and none of the points it
merely trialled and rejected. On this run there turn out to be 109 of them: the
parameters stop moving during the sixth outer step and every one of the remaining
494 outer calls is a no-op. ``--points`` of them, ending at the frozen one, are
the points the spectrum is computed at.

**Why it stops is worth keeping separate from whether it converged**, and the
stop reason is read off the optimizer's own state rather than guessed at --
``[stop]`` below reports it. It is not the gradient test and not a failed line
search: ``torch.optim.LBFGS`` breaks out of its inner loop at
``gtd > -tolerance_change`` before the line search is ever called, and at the
frozen point ``g.d = -8.4e-10`` against a ``tolerance_change`` of ``1e-9``. That
threshold is absolute and this objective is of order ``1e-6``, so a directional
derivative the optimizer treats as "no predicted decrease" is a *relative*
decrease of some 4e-4 -- the run stops on a default that was never scaled to the
loss it is being applied to, at a point where the gradient is 3.8e-5 and nowhere
near zero. So "gradient ~ 0" is a statement about the step and not about the
slope, and the Hessian is what says whether the point it froze at was on its way
to a minimum.

**The matrix.** ``H = d^2 L / d(theta)^2`` of the weighted total
``data + 1e-4*(pde + bc + ic)`` on the frozen batch -- the exact function L-BFGS
was descending, not a proxy -- for all 8 705 parameters, 8 705 x 8 705 dense.
Rows are built 64 at a time by a batched double-backward (``is_grads_batched``),
which vmaps the second backward over a chunk of basis vectors; the third
derivative that the PDE residual needs comes for free, since ``model.derivatives``
already builds its input-derivative graph with ``create_graph=True``.

**Float32 builds it, float64 settles it.** The network is float32, so the
Hessian is assembled in float32 and its eigenvalues are then computed in float64
-- which makes them exact for a matrix that is itself only accurate to about
1e-7 relative. That matters here and nowhere else: an eigenvalue of a wide
network's Hessian is *expected* to sit at zero (flat directions outnumber curved
ones), and "is it a small negative number or a rounding error" is precisely the
question. Two things are done about it. The noise floor is measured rather than
guessed -- ``H`` is built row-wise, so ``H_ij`` and ``H_ji`` are computed
independently and ``max|H - H^T|`` is a direct reading of the arithmetic's error
before symmetrisation. And the smallest eigenvalue is re-measured in float64 with
the model, batch and residuals all promoted: the Rayleigh quotient of the float32
eigenvector, and Lanczos (``eigsh``, smallest algebraic) started from it. The
verdict is then read off the float64 number and not off the float32 floor, which
is the resolution of the matrix rather than of the eigenvalue -- on this run the
deciding ``lambda_min`` falls *under* that floor and is still negative when it is
measured properly, so letting the floor decide would have answered the question
backwards.

Prints to stdout; ``--npz`` also saves every eigenvalue and ``--json`` the table.

Examples::

    python scripts/lbfgs_hessian_spectrum.py
    python scripts/lbfgs_hessian_spectrum.py --points 4 --no-verify
    python scripts/lbfgs_hessian_spectrum.py --run-dir runs/cpimlp-64x3-175W-lbfgs-warm-20260730-155147
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import sys
import time
from pathlib import Path

# The project's modules live one directory up; `scripts/` is not a package, so
# this puts the root on the path rather than asking every caller to set
# PYTHONPATH. Matches `scripts/control_losses.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from dataset import DATA_ROOT, SimulationDataset
from models.cpimlp.dataset import CPiMLPDataset
from models.cpimlp.loss import (
    PROPERTIES,
    LossWeights,
    PINNLoss,
    ResidualScales,
    peak_laser_flux,
)
from models.cpimlp.train import build_model, evaluate
from utils import load_checkpoint, resolve_device, seed_everything

# The run this script is about, and the Adam checkpoint it was warm-started from.
RUN_NAME = "cpimlp-64x3-175W-lbfgs-warm-20260730-155147"
INIT_FROM = PROJECT_ROOT / "checkpoints/cpimlp/cpimlp-64x3-175W-20260730-142236.pt"
RUN_DIR = PROJECT_ROOT / "runs" / RUN_NAME
CORPUS_DIR = DATA_ROOT / "train_175W"

# `torch.linalg.eigh` on a matrix built in float32 cannot resolve an eigenvalue
# smaller than the arithmetic's own error, and the interesting ones here are
# exactly that small. sqrt(n)*eps*||H|| is the textbook bound on the eigenvalue
# error of a symmetric perturbation; the measured asymmetry of the unsymmetrised
# H is the same quantity read off the matrix itself, and the floor used is
# whichever of the two is larger.
FLOAT32_EPS = float(np.finfo(np.float32).eps)

# The same bound for the float64 re-measurement, which is around 1e-13 here and
# so is not a floor in any practical sense. It is what decides the verdict
# whenever the float64 pass ran: an eigenvalue too small for the float32 matrix
# to resolve is not thereby zero, and on this run the deciding one is exactly
# that -- |lambda_min| lands *under* the float32 floor and is still, measured
# properly, negative by eight orders of magnitude more than float64 can confuse.
FLOAT64_EPS = float(np.finfo(np.float64).eps)


class RecordingLBFGS(torch.optim.LBFGS):
    """L-BFGS that keeps every iterate its line search accepted.

    ``torch.optim.LBFGS`` moves the parameters through ``_add_grad`` in two very
    different situations: once per inner iteration to apply the step the strong-
    Wolfe search settled on, and repeatedly inside ``_directional_evaluate`` to
    price a *trial* step that is then rolled back. Only the first is an iterate
    of the algorithm, and the flag below is what tells them apart -- without it
    the recording would be dominated by points the optimizer explicitly rejected.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._in_line_search = False
        self.iterates: list[torch.Tensor] = []
        self.step_sizes: list[float] = []

    def _flat_params(self) -> torch.Tensor:
        return torch.cat([p.detach().reshape(-1) for p in self._params]).clone()

    def _directional_evaluate(self, closure, x, t, d):  # type: ignore[override]
        self._in_line_search = True
        try:
            return super()._directional_evaluate(closure, x, t, d)
        finally:
            self._in_line_search = False

    def _add_grad(self, step_size, update):  # type: ignore[override]
        super()._add_grad(step_size, update)
        if not self._in_line_search:
            self.iterates.append(self._flat_params())
            self.step_sizes.append(float(step_size))


# ---------------------------------------------------------------------------
# The run, rebuilt
# ---------------------------------------------------------------------------


def rebuild(args: argparse.Namespace, device: torch.device) -> dict:
    """Corpus, split, frozen batch, model and objective, in `train.py`'s order.

    The order is not incidental. The split and the batch are drawn from one
    generator seeded with ``--seed``, so anything inserted between them moves
    every row that follows; this reproduces ``models/cpimlp/train.py`` call for
    call, which is why the objective at the warm start comes out equal to the
    ``loss/total`` the original run logged at step 1 rather than merely close.
    """
    seed_everything(args.seed)
    corpus = SimulationDataset.from_dir(
        args.data_dir,
        dtype=torch.float32,
        device=device,
        clip_below=None,
        exclude_steps=args.exclude,
    )
    domain = corpus.domain
    temperature_rise = corpus.temperature_rise(PROPERTIES.ambient_temperature)
    physics_power = (
        float(corpus.powers.mean()) if args.physics_power is None else args.physics_power
    )

    generator = torch.Generator(device=device).manual_seed(args.seed)
    train_split, val_split = corpus.split(args.val_fraction, generator)
    sampler = CPiMLPDataset(
        train_split,
        generator,
        physics_power=physics_power,
        domain=domain,
        gaussian_exponent_scale=args.gaussian_exponent_scale,
    )

    model, architecture = build_model(
        domain,
        temperature_rise,
        physics_power,
        hidden_layers=tuple(args.hidden),
    )
    model = model.to(device=device, dtype=torch.float32)
    state = load_checkpoint(args.init_from, map_location=device)
    model.load_state_dict(state["model"])

    scales = ResidualScales.characteristic(
        properties=PROPERTIES,
        temperature_rise=temperature_rise,
        time_scale=float(domain.upper[3]),
        peak_flux=float(peak_laser_flux(corpus.max_power)),
    )
    weights = LossWeights(data=args.w_data, pde=args.w_pde, bc=args.w_bc, ic=args.w_ic)
    criterion = PINNLoss(PROPERTIES, weights=weights, scales=scales)
    batches = sampler.batches(args.batch_data, args.batch_physics, args.batch_boundary)

    return {
        "model": model,
        "architecture": architecture,
        "criterion": criterion,
        "batches": batches,
        "val_split": val_split,
        "physics_power": physics_power,
        "warm_start_rmse": float(state["val_rmse"]),
    }


def replay(args: argparse.Namespace, built: dict) -> tuple[RecordingLBFGS, list[dict]]:
    """Run the L-BFGS trajectory again, recording every accepted iterate.

    The closure is ``train.py``'s, gradient clipping included: it never fires at
    these gradient norms, but the trajectory has to be the run's own and not a
    tidied-up version of it.
    """
    model = built["model"]
    criterion = built["criterion"]
    batches = built["batches"]
    parameters = list(model.parameters())

    optimizer = RecordingLBFGS(
        parameters,
        lr=args.lr,
        history_size=args.lbfgs_history,
        max_iter=args.lbfgs_max_iter,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad(set_to_none=True)
        total, _ = criterion(model, **batches)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        return total

    model.train()
    # One evaluation of the objective before the first step, which is what makes
    # the replay land on the original run's trajectory *exactly* rather than to
    # three digits. The original had `--align-every 1`, so `train.py` ran its
    # alignment probe -- a forward and a backward -- before ever calling
    # `optimizer.step`, and that first pass is what settles CUDA's kernel
    # selection for every pass after it. Without it the arithmetic differs in the
    # last bits from the very first line search, and 111 line-searched steps turn
    # that into a 0.5 % difference in the frozen objective and a different number
    # of accepted iterates. It is not a warm-up trick: it is a pass the run did
    # and this replay would otherwise be missing.
    if args.warmup:
        closure()
    previous = flat_params(parameters)
    log: list[dict] = []
    frozen = 0
    started = time.time()
    for outer in range(1, args.iterations + 1):
        loss = optimizer.step(closure)
        current = flat_params(parameters)
        moved = float((current - previous).norm())
        previous = current
        log.append(
            {
                "outer": outer,
                "loss": float(loss.detach()),
                "moved": moved,
                "accepted": len(optimizer.iterates),
            }
        )
        frozen = frozen + 1 if moved == 0.0 else 0
        if args.freeze_stop and frozen >= args.freeze_stop:
            break
    log[-1]["seconds"] = time.time() - started
    return optimizer, log


def flat_params(parameters) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in parameters]).clone()


def set_flat_params(parameters, vector: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for parameter in parameters:
            size = parameter.numel()
            parameter.copy_(vector[offset : offset + size].view_as(parameter))
            offset += size


def tensorboard_reference(run_dir: Path) -> dict[str, dict[int, float]] | None:
    """``loss/total`` and ``val/rmse`` as the original run recorded them.

    Optional, and deliberately so: the replay stands on its own, and this only
    exists so that a claim about *that* run can be checked against what that run
    actually wrote.
    """
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except ImportError:
        return None
    if not run_dir.exists():
        return None
    accumulator = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    available = accumulator.Tags()["scalars"]
    return {
        tag: {scalar.step: scalar.value for scalar in accumulator.Scalars(tag)}
        for tag in ("loss/total", "val/rmse")
        if tag in available
    }


# ---------------------------------------------------------------------------
# The Hessian
# ---------------------------------------------------------------------------


def objective(criterion: PINNLoss, model, batches) -> torch.Tensor:
    total, _ = criterion(model, **batches)
    return total


def dense_hessian(
    criterion: PINNLoss, model, batches, chunk: int
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """``(H, gradient, loss, asymmetry)`` -- the full matrix, a chunk of rows at a time.

    ``H[i]`` is the Hessian-vector product with the ``i``-th basis vector, and a
    chunk of them is taken in one batched double-backward. ``asymmetry`` is
    ``max|H - H^T|`` *before* symmetrising: the two triangles are computed by
    separate passes over the same graph, so their disagreement is a measurement
    of the floating-point error in the entries rather than an estimate of it.
    """
    parameters = list(model.parameters())
    loss = objective(criterion, model, batches)
    gradients = torch.autograd.grad(loss, parameters, create_graph=True)
    flat_gradient = torch.cat([g.reshape(-1) for g in gradients])
    size = flat_gradient.numel()

    hessian = torch.empty((size, size), device=flat_gradient.device, dtype=flat_gradient.dtype)
    for start in range(0, size, chunk):
        stop = min(start + chunk, size)
        basis = torch.zeros(stop - start, size, device=hessian.device, dtype=hessian.dtype)
        basis[torch.arange(stop - start), torch.arange(start, stop)] = 1.0
        rows = torch.autograd.grad(
            flat_gradient,
            parameters,
            grad_outputs=basis,
            is_grads_batched=True,
            retain_graph=True,
        )
        hessian[start:stop] = torch.cat([r.reshape(stop - start, -1) for r in rows], dim=1)

    asymmetry = float((hessian - hessian.T).abs().max())
    hessian = 0.5 * (hessian + hessian.T)
    return hessian, flat_gradient.detach(), float(loss.detach()), asymmetry


def cast_batches(batches: dict, dtype: torch.dtype) -> dict:
    """The same point sets in another precision, as leaves.

    ``PINNLoss`` turns ``coords`` into a differentiable leaf itself (in place, via
    ``_with_grad``), so every tensor here is detached first: a cast of a tensor
    that already requires grad is not a leaf, and the loss refuses those.
    """
    out = {}
    for name, points in batches.items():
        if points is None:
            out[name] = None
            continue
        replacements = {}
        for field in dataclasses.fields(points):
            value = getattr(points, field.name)
            if torch.is_tensor(value):
                value = value.detach()
                if value.is_floating_point():
                    value = value.to(dtype)
            replacements[field.name] = value
        out[name] = dataclasses.replace(points, **replacements)
    return out


def verify_float64(
    criterion: PINNLoss,
    model64,
    batches64,
    vector: torch.Tensor,
    tolerance: float,
    maxiter: int,
) -> dict:
    """Re-measure the smallest eigenvalue with the whole objective in float64.

    ``vector`` is the float32 eigenvector for it, and it is used twice. First as
    the Rayleigh quotient ``v'Hv``, which costs one Hessian-vector product and
    settles the question on its own: ``v'Hv >= lambda_min`` for any unit ``v``,
    so a negative Rayleigh quotient is a *proof* that a negative eigenvalue
    exists, whatever the float32 matrix it came from was accurate to. Then as the
    starting vector for Lanczos, which turns the bound into the eigenvalue
    itself; it starts close, but the bottom of this spectrum is a dense cluster
    and convergence still costs thousands of products.
    """
    from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

    parameters = list(model64.parameters())
    loss = objective(criterion, model64, batches64)
    gradients = torch.autograd.grad(loss, parameters, create_graph=True)
    flat_gradient = torch.cat([g.reshape(-1) for g in gradients])
    size = flat_gradient.numel()
    device = flat_gradient.device
    counter = {"matvecs": 0}

    def hessian_vector(v: torch.Tensor) -> torch.Tensor:
        counter["matvecs"] += 1
        products = torch.autograd.grad(
            flat_gradient, parameters, grad_outputs=v, retain_graph=True
        )
        return torch.cat([p.reshape(-1) for p in products]).detach()

    def matvec(v: np.ndarray) -> np.ndarray:
        tensor = torch.as_tensor(np.asarray(v, dtype=np.float64).reshape(-1), device=device)
        return hessian_vector(tensor).cpu().numpy()

    start = vector.to(device=device, dtype=torch.float64)
    start = start / start.norm()
    rayleigh = float(start.dot(hessian_vector(start)))

    operator = LinearOperator((size, size), matvec=matvec, dtype=np.float64)
    try:
        values = eigsh(
            operator,
            k=1,
            which="SA",
            v0=start.cpu().numpy(),
            tol=tolerance,
            maxiter=maxiter,
            return_eigenvectors=False,
        )
        smallest = float(values[0])
        converged = True
    except ArpackNoConvergence as failure:
        smallest = float(failure.eigenvalues[0]) if failure.eigenvalues.size else float("nan")
        converged = False

    return {
        "loss": float(loss.detach()),
        "gradient_norm": float(flat_gradient.detach().norm()),
        "rayleigh": rayleigh,
        "lambda_min": smallest,
        "converged": converged,
        "matvecs": counter["matvecs"],
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def report_replay(log: list[dict], reference: dict | None, val_rmse: dict) -> None:
    moved = [entry for entry in log if entry["moved"] > 0.0]
    print("\n[replay] per outer step: the objective L-BFGS returns, and how far it moved")
    print("  outer         loss        |d theta|   accepted iterates")
    for entry in log:
        if entry["outer"] <= len(moved) + 3 or entry["outer"] == log[-1]["outer"]:
            print(
                f"  {entry['outer']:5d}  {entry['loss']:.10e}  {entry['moved']:.3e}"
                f"   {entry['accepted']:5d}"
            )
    print(
        f"  parameters last moved during outer step {len(moved)}; "
        f"{len(log) - len(moved)} of the {len(log)} replayed steps are no-ops"
    )

    if reference is None:
        print("\n[check] no run directory to compare against (--run-dir)")
        return
    print("\n[check] replay vs. what the original run logged")
    print("  quantity                     replay        original      rel. diff")
    rows = []
    losses = reference.get("loss/total", {})
    if 1 in losses:
        rows.append(("loss/total @ outer 1", log[0]["loss"], losses[1]))
    if losses:
        last = max(losses)
        rows.append((f"loss/total, frozen (vs {last})", log[-1]["loss"], losses[last]))
    rmses = reference.get("val/rmse", {})
    if rmses:
        last = max(rmses)
        for value in val_rmse.values():
            rows.append((f"val/rmse, frozen (vs {last})", value, rmses[last]))
    for name, mine, theirs in rows:
        relative = abs(mine - theirs) / abs(theirs) if theirs else float("nan")
        print(f"  {name:<28} {mine:12.6g}  {theirs:12.6g}  {relative:9.2e}")
    worst = max((abs(m - t) / abs(t) for _, m, t in rows if t), default=float("nan"))
    print("  exact agreement is the expectation here, not a nicety: same seed, same")
    print("  split, same frozen batch, same warm start, and the pass before the first")
    print("  step that `replay` documents. A chaotic trajectory reproduces entirely")
    print(f"  or not at all, so read this as a binary. Worst difference: {worst:.1e}")


def report_stop_reason(optimizer: RecordingLBFGS) -> dict:
    """Which of L-BFGS's own exit tests ended the run, read off its state.

    ``torch.optim.LBFGS`` has four ways out of its inner loop and they mean very
    different things about the point it left the parameters at. Two of them fire
    before the line search is called -- the gradient test
    (``max|g| <= tolerance_grad``), which is the one that would mean *converged*,
    and the direction test (``gtd > -tolerance_change``), which only means the
    quasi-Newton direction no longer predicts a decrease large enough for a
    threshold that is absolute and knows nothing about the scale of this loss.
    Reporting which one fired keeps "the optimizer stopped" from being read as
    "the optimizer arrived".
    """
    group = optimizer.param_groups[0]
    state = optimizer.state[optimizer._params[0]]
    gradient = optimizer._gather_flat_grad()
    direction = state.get("d")
    gtd = float(gradient.dot(direction)) if direction is not None else float("nan")
    tolerance_grad = group["tolerance_grad"]
    tolerance_change = group["tolerance_change"]
    largest = float(gradient.abs().max())

    if largest <= tolerance_grad:
        reason = "gradient test: max|g| <= tolerance_grad -- a stationary point"
    elif not (gtd <= -tolerance_change):
        reason = (
            "direction test: gtd > -tolerance_change -- the step is refused before "
            "the line search, on an absolute threshold, at a non-zero gradient"
        )
    else:
        reason = "neither pre-line-search test; the line search itself returned no step"

    print("\n[stop] why L-BFGS stopped moving, from the optimizer's state")
    print(f"  |g|              {float(gradient.norm()):.4e}")
    print(f"  max|g|           {largest:.4e}   tolerance_grad   {tolerance_grad:.1e}")
    print(f"  g.d              {gtd:+.4e}   tolerance_change {tolerance_change:.1e}")
    print(f"  inner iterations {state.get('n_iter')}   curvature pairs held {len(state.get('old_dirs', []))}")
    print(f"  -> {reason}")
    return {
        "gradient_norm": float(gradient.norm()),
        "gradient_max": largest,
        "gtd": gtd,
        "tolerance_grad": tolerance_grad,
        "tolerance_change": tolerance_change,
        "reason": reason,
    }


def report_spectra(records: list[dict]) -> None:
    print("\n[hessian] eigenvalues of the frozen-batch objective, per iterate")
    print(
        "      k  outer     loss          |g|       lambda_min    lambda_max"
        "     neg   neg>floor      floor    verdict"
    )
    for record in records:
        print(
            f"  {record['iterate']:5d}  {record['outer']:5d}  {record['loss']:.4e}"
            f"  {record['gradient_norm']:.3e}  {record['lambda_min']:+.4e}"
            f"  {record['lambda_max']:.4e}  {record['negative']:6d}"
            f"  {record['negative_above_floor']:9d}  {record['floor']:.2e}"
            f"    {record['verdict']}"
        )
    print(
        "  neg          eigenvalues below zero as the float32 matrix reports them\n"
        "  neg>floor    of those, the ones float32 can tell apart from zero at all\n"
        "  floor        max(measured asymmetry of H, sqrt(n)*eps32*lambda_max)\n"
        "  verdict      what float32 alone supports; [float64] below overrules it"
    )


def report_verification(records: list[dict]) -> None:
    verified = [r for r in records if r.get("verify")]
    if not verified:
        return
    print("\n[float64] the smallest eigenvalue, re-measured with everything promoted")
    print(
        "  Rayleigh(f64) = v'Hv for the float32 eigenvector v, which is an upper "
        "bound on\n  lambda_min -- negative there already proves a negative "
        "eigenvalue exists"
    )
    print("      k   lambda_min(f32)   Rayleigh(f64)   lambda_min(f64)   matvecs   |g|(f64)")
    for record in verified:
        check = record["verify"]
        mark = "" if check["converged"] else "  (Lanczos did not converge)"
        print(
            f"  {record['iterate']:5d}   {record['lambda_min']:+.6e}   {check['rayleigh']:+.6e}"
            f"   {check['lambda_min']:+.6e}   {check['matvecs']:7d}   {check['gradient_norm']:.3e}"
            f"{mark}"
        )


def report_verdict(records: list[dict]) -> None:
    """Positive definite or not, decided at the best precision each point has.

    The float32 floor decides nothing once the float64 pass has run. It is the
    resolution of the *matrix*, not of the eigenvalue: a lambda_min that falls
    under it is one float32 could not have found, and re-measuring it properly is
    the whole point of the second pass. Only where verification was skipped does
    the float32 floor set the threshold, and there a small negative eigenvalue is
    reported as undecided rather than as zero.
    """
    print("\n[verdict] all eigenvalues positive?")
    for record in records:
        check = record.get("verify")
        smallest = check["lambda_min"] if check else record["lambda_min"]
        floor = record["floor64"] if check else record["floor"]
        precision = "float64" if check else "float32"
        ratio = abs(smallest) / record["lambda_max"] if record["lambda_max"] else float("nan")
        if smallest > floor:
            answer = "YES -- positive definite, a local minimum of the frozen-batch objective"
        elif smallest >= -floor:
            answer = "undecided -- |lambda_min| is under the noise floor, at best semi-definite"
        else:
            resolvable = record["negative_above_floor"]
            answer = (
                f"NO -- indefinite: lambda_min {smallest:+.4e} "
                f"({ratio:.1e} of lambda_max), so a descent direction is left; "
                f"{resolvable} of the negative eigenvalues are large enough for float32"
            )
        print(
            f"  iterate {record['iterate']:4d} (outer {record['outer']:3d}) [{precision}]: {answer}"
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="lbfgs_hessian_spectrum.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path, default=CORPUS_DIR)
    parser.add_argument("--init-from", type=Path, default=INIT_FROM)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=RUN_DIR,
        help="the original run's TensorBoard directory, for the reproduction check",
    )
    parser.add_argument(
        "--points",
        type=int,
        default=10,
        help="how many of the last accepted iterates to take the Hessian at",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=64,
        help="rows of the Hessian per batched double-backward; 64 is the sweet "
        "spot on a 12 GB card, and 256 thrashes",
    )
    parser.add_argument("--no-verify", dest="verify", action="store_false")
    parser.add_argument(
        "--no-warmup",
        dest="warmup",
        action="store_false",
        help="skip the objective evaluation that precedes the first step; the "
        "original run made one (its alignment probe) and without it the replay "
        "diverges from that run in the third digit -- see `replay`",
    )
    parser.add_argument("--verify-tol", type=float, default=1e-6)
    parser.add_argument("--verify-maxiter", type=int, default=2000)
    parser.add_argument(
        "--freeze-stop",
        type=int,
        default=5,
        help="stop the replay after this many consecutive no-op outer steps; 0 "
        "replays all --iterations of them, which changes nothing but the runtime",
    )
    # The run's own hyperparameters. Defaults are what it was trained with, so
    # nothing below normally has to be passed.
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1.0)
    parser.add_argument("--lbfgs-history", type=int, default=100)
    parser.add_argument("--lbfgs-max-iter", type=int, default=20)
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 64, 64])
    parser.add_argument("--batch-data", type=int, default=4096)
    parser.add_argument("--batch-physics", type=int, default=2048)
    parser.add_argument("--batch-boundary", type=int, default=1024)
    parser.add_argument("--w-data", type=float, default=1.0)
    parser.add_argument("--w-pde", type=float, default=1e-4)
    parser.add_argument("--w-bc", type=float, default=1e-4)
    parser.add_argument("--w-ic", type=float, default=1e-4)
    parser.add_argument("--gaussian-exponent-scale", type=float, default=1.0)
    parser.add_argument("--physics-power", type=float, default=None)
    parser.add_argument("--exclude", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--npz",
        type=Path,
        default=PROJECT_ROOT / "figures/analysis/lbfgs-hessian-cpimlp.npz",
        help="every eigenvalue of every point, saved; the table only prints the ends",
    )
    parser.add_argument("--json", type=Path, default=None, help="the table, as a file")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = resolve_device(args.device)
    torch.set_default_dtype(torch.float32)

    print(f"[setup] run       {RUN_NAME}")
    print(f"[setup] warm from {args.init_from}")
    print(f"[setup] device={device} corpus={args.data_dir}")

    built = rebuild(args, device)
    model = built["model"]
    criterion = built["criterion"]
    batches = built["batches"]
    parameters = list(model.parameters())
    size = sum(p.numel() for p in parameters)
    print(
        f"[setup] params={size} physics_power={built['physics_power']:g} W "
        f"warm-start val RMSE {built['warm_start_rmse']:.3f} K"
    )

    optimizer, log = replay(args, built)
    accepted = optimizer.iterates
    print(
        f"[replay] {len(log)} outer steps in {log[-1]['seconds']:.1f} s, "
        f"{len(accepted)} accepted inner iterates"
    )

    # The frozen point, and the validation RMSE there -- the second half of the
    # comparison with the original run, and the reason that run was abandoned.
    model.eval()
    frozen_rmse, _ = evaluate(model, built["val_split"])
    model.train()
    report_replay(log, tensorboard_reference(args.run_dir), {log[-1]["outer"]: frozen_rmse})
    stop = report_stop_reason(optimizer)

    # Iterates that actually moved, most recent last. The last of them is where
    # the run stopped; --points of them ending there are what gets a Hessian.
    moved: list[int] = []
    previous = None
    for index, vector in enumerate(accepted):
        if previous is None or not torch.equal(vector, previous):
            moved.append(index)
        previous = vector
    chosen = moved[-args.points :]
    outer_of: dict[int, int] = {}
    seen = 0
    for entry in log:
        while seen < entry["accepted"]:
            outer_of[seen] = entry["outer"]
            seen += 1
    if len(chosen) < args.points:
        print(f"[note] only {len(chosen)} distinct iterates exist; taking all of them")
    print(
        f"[hessian] {len(chosen)} points: accepted iterates "
        f"{chosen[0] + 1}..{chosen[-1] + 1} of {len(accepted)}"
    )

    model64 = None
    batches64 = None
    if args.verify:
        model64 = copy.deepcopy(model).to(dtype=torch.float64)
        batches64 = cast_batches(batches, torch.float64)

    records: list[dict] = []
    spectra: dict[str, np.ndarray] = {}
    for position, index in enumerate(chosen, start=1):
        vector = accepted[index].to(device)
        set_flat_params(parameters, vector)
        started = time.time()
        hessian, gradient, loss, asymmetry = dense_hessian(
            criterion, model, batches, args.chunk
        )
        build_seconds = time.time() - started

        values, vectors = torch.linalg.eigh(hessian.double().cpu())
        eigenvalues = values.numpy()
        largest = float(eigenvalues[-1])
        smallest = float(eigenvalues[0])
        floor = max(asymmetry, float(np.sqrt(size)) * FLOAT32_EPS * abs(largest))
        negative = int((eigenvalues < 0).sum())
        negative_above_floor = int((eigenvalues < -floor).sum())
        del hessian

        record = {
            "iterate": index + 1,
            "outer": outer_of.get(index, -1),
            "loss": loss,
            "gradient_norm": float(gradient.norm()),
            "lambda_min": smallest,
            "lambda_max": largest,
            "negative": negative,
            "negative_above_floor": negative_above_floor,
            "asymmetry": asymmetry,
            "floor": floor,
            "floor64": float(np.sqrt(size)) * FLOAT64_EPS * abs(largest),
            "seconds": build_seconds,
            "verdict": (
                "PD" if smallest > 0 else ("PSD" if smallest > -floor else "indefinite")
            ),
        }

        if args.verify:
            set_flat_params(list(model64.parameters()), vector.double())
            record["verify"] = verify_float64(
                criterion,
                model64,
                batches64,
                vectors[:, 0],
                args.verify_tol,
                args.verify_maxiter,
            )

        records.append(record)
        spectra[f"iterate_{index + 1}"] = eigenvalues
        print(
            f"  [{position}/{len(chosen)}] iterate {index + 1:4d}: "
            f"lambda_min {smallest:+.4e}  lambda_max {largest:.4e}  "
            f"neg {negative}  ({build_seconds:.0f} s)"
        )

    report_spectra(records)
    report_verification(records)
    report_verdict(records)

    if args.npz is not None:
        args.npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.npz,
            iterates=np.array([r["iterate"] for r in records]),
            outer=np.array([r["outer"] for r in records]),
            **spectra,
        )
        print(f"\n[save] {args.npz}")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps({"run": RUN_NAME, "stop": stop, "points": records}, indent=2),
            encoding="utf-8",
        )
        print(f"[save] {args.json}")


if __name__ == "__main__":
    main()
