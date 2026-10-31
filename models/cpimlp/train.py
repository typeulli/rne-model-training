"""Train CPiMLP on laser-scan temperature fields with PINN losses, blind to ``P``.

Invoked through the top-level dispatcher::

    python train.py cpimlp --iterations 20000

Identical to ``models/pimlp/train.py`` -- same objective, same collocation
batches, same ``--w-*`` weights, same iteration count -- except that the laser
power is not among the network's inputs. The iteration-based loop comes with the
PINN objective: the physics batches are resampled every step, so there is no epoch
to speak of.

One thing does not survive the removal of ``P``, and it is worth being explicit
about because it is a choice and not a consequence. The top-surface boundary
condition has the laser in it, and the laser's flux is proportional to its power;
the heat equation with no source in it is not this problem. So the power leaves
the network but stays in the physics, and the question is which power the physics
should be about. It is pinned to a single ``--physics-power`` (defaulting to the
mean of the corpus, 175 W for the shipped sweep) rather than sampled per batch, so
that the PDE and the boundary conditions describe one definite, self-consistent
problem instead of demanding a different heat flux at the same point from one step
to the next for a reason the network cannot observe.

What that leaves is a model pulled in two directions: the physics terms describe
the 175 W problem, while the data term still draws labels from all seven powers
and can do no better than their mean. The two do not agree, and no setting of
``--physics-power`` makes them agree -- that is not a defect in the setup but the
thing the setup is built to show. The process parameter is not decoration on this
problem; take it away and the physics and the data stop being about the same
experiment. The number to read off this run is the gap to ``pimlp``, whose only
advantage is that it knows which power it is answering for.

Every quantity below is SI (metres, seconds, Kelvin); the raw ``.npy`` files store
millimetres and are converted by :mod:`dataset` on load.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import DEFAULT_DATA_DIR, Domain, SimulationDataset
from utils import (
    DEFAULT_LOG_DIR,
    BestCheckpoint,
    add_optimizer_args,
    alignment_group,
    build_optimizer,
    count_parameters,
    field_alignment,
    gradient_alignment,
    load_checkpoint,
    make_run_name,
    resolve_checkpoint_path,
    resolve_device,
    resolve_lr,
    resolve_run_dir,
    seed_everything,
)

from .dataset import CPiMLPDataset, normalisation
from .loss import (
    PROPERTIES,
    LossWeights,
    PINNLoss,
    ResidualScales,
    data_field_gradient,
    peak_laser_flux,
    pde_field_gradient,
)
from .model import ControlPhysicsMLP

MODEL_NAME = "cpimlp"

# Sub-ambient rows (~5%, minimum 289.8 K) are a solver artefact: with heating
# only, T can never fall below T_amb. Left untouched by default rather than
# silently editing the source data.
CLIP_SUBAMBIENT = False

# Hidden-layer activations selectable from the command line. The chosen class is
# stored in the architecture dict, so the agent rebuilds the network with the same
# one rather than the constructor default. Every one here has a non-vanishing
# second derivative, which the PDE residual needs (ReLU would zero the Laplacian).
ACTIVATIONS = {
    "silu": torch.nn.SiLU,
    "sigmoid": torch.nn.Sigmoid,
    "tanh": torch.nn.Tanh,
}


@torch.no_grad()
def evaluate(
    model: ControlPhysicsMLP, split: SimulationDataset, chunk: int = 65536
) -> tuple[float, float]:
    """Return ``(rmse, max_abs_error)`` in Kelvin over every point of ``split``.

    ``split.power`` is never read: the model has nowhere to put it. Every row is
    scored against a prediction that depends on ``(x, y, z, t)`` alone, so the
    seven powers in the split are seven different targets for the same output --
    which is exactly the error this model exists to exhibit.
    """
    squared_error = 0.0
    worst = 0.0
    for start in range(0, len(split), chunk):
        stop = start + chunk
        error = model(split.coords[start:stop]) - split.temperature[start:stop]
        squared_error += float(error.pow(2).sum())
        worst = max(worst, float(error.abs().max()))
    return math.sqrt(squared_error / len(split)), worst


def build_model(
    domain: Domain,
    temperature_rise: float,
    physics_power: float,
    hidden_layers: tuple[int, ...] = (256, 256, 256, 256),
    gaussian_exponent_scale: float = 1.0,
    activation: type[torch.nn.Module] = torch.nn.SiLU,
) -> tuple[ControlPhysicsMLP, dict]:
    """Instantiate the network with normalisation baked in from the data statistics.

    The keyword dict is returned alongside so it can be stored in the checkpoint;
    ``agent.py`` rebuilds the network from it without re-reading the dataset.
    ``max_power`` is not among the arguments -- PiMLP needs it to normalise its
    ``P`` column and this network has none.
    """
    input_mean, input_scale = normalisation(domain)
    architecture = dict(
        hidden_layers=hidden_layers,
        activation=activation,
        input_mean=input_mean,
        input_scale=input_scale,
        temperature_offset=PROPERTIES.ambient_temperature,
        temperature_scale=temperature_rise,
        gaussian_exponent_scale=gaussian_exponent_scale,
        physics_power=physics_power,
    )
    return ControlPhysicsMLP(**architecture), architecture


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=f"train.py {MODEL_NAME}", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--exclude",
        type=int,
        default=0,
        metavar="N",
        help="drop the first N time steps of the corpus before training. Applied "
        "before the split, so they are absent from the validation half too; the "
        "domain contracts with them, which moves the initial-condition term onto "
        "the earliest step left -- where it is fitted to the field the solver had "
        "there rather than to ambient",
    )
    parser.add_argument("--iterations", type=int, default=20000)
    add_optimizer_args(parser)
    parser.add_argument(
        "--hidden", type=int, nargs="+", default=[256, 256, 256, 256], help="hidden layer widths"
    )
    parser.add_argument(
        "--activation",
        choices=tuple(ACTIVATIONS),
        default="silu",
        help="hidden-layer activation; stored in the checkpoint so the agent "
        "rebuilds the network with the same one. All choices keep a non-zero "
        "second derivative, which the PDE residual needs",
    )
    parser.add_argument("--batch-data", type=int, default=4096)
    parser.add_argument("--batch-physics", type=int, default=2048)
    parser.add_argument("--batch-boundary", type=int, default=1024)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--log-every", type=int, default=250, help="validation and console cadence")
    parser.add_argument("--scalar-every", type=int, default=25, help="TensorBoard loss cadence")
    parser.add_argument(
        "--align-every",
        type=int,
        default=1000,
        metavar="N",
        help="every N iterations, differentiate each loss term separately and log "
        "the pairwise cosines and gradient norms under `align/`; 0 disables it. "
        "Costs one extra backward pass per term when it fires (default: every "
        "1000). See utils.gradient_alignment",
    )
    parser.add_argument(
        "--align-curvature",
        action="store_true",
        help="add the second-order family to --align-every: how each term's "
        "gradient CHANGED since the last measurement, against the step the "
        "parameters took. These are the (s, y) pairs L-BFGS builds its curvature "
        "from, so `curv_<term>` (= s'y) shows which term supplies the positive "
        "curvature the update needs and which one opposes it. Only meaningful at "
        "a small --align-every",
    )
    parser.add_argument(
        "--field-every",
        type=int,
        default=0,
        metavar="N",
        help="every N iterations, take the variational derivative of the data and "
        "conduction terms with respect to the TEMPERATURE FIELD itself -- not the "
        "parameters -- and log their cosine, sizes and concentration under "
        "`field/`; 0 disables it. Where --align-every reports geometry the network "
        "induces, this reports geometry the physics has on its own: whether the two "
        "terms want T pushed the same way at the same point. Costs a fourth-order "
        "derivative of the network when it fires (see loss.pde_field_gradient), so "
        "it wants a much larger N than --align-every does",
    )
    parser.add_argument(
        "--field-batch",
        type=int,
        default=2048,
        metavar="N",
        help="labelled probe points --field-every is measured on. Separate from "
        "--batch-data because the fourth-order graph is what sets the ceiling here, "
        "not the loss; lower it if the measurement runs out of memory",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--double", action="store_true", help="run in float64")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="defaults to checkpoints/cpimlp/<run-name>.pt",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="warm-start from an existing checkpoint's weights before training; the "
        "architecture (--hidden) must match. Used to continue an Adam-trained model "
        "with L-BFGS instead of starting L-BFGS from a random init",
    )
    parser.add_argument("--logdir", type=Path, default=DEFAULT_LOG_DIR, help="TensorBoard output")
    parser.add_argument("--run-name", type=str, default=None, help="subdirectory under --logdir")
    parser.add_argument("--tag", type=str, default=None, help="label folded into the run name")
    parser.add_argument("--no-progress", action="store_true", help="disable the tqdm bar")
    parser.add_argument("--w-data", type=float, default=1.0)
    parser.add_argument("--w-pde", type=float, default=1e-4)
    parser.add_argument("--w-bc", type=float, default=1e-4)
    parser.add_argument("--w-ic", type=float, default=1e-4)
    parser.add_argument(
        "--gaussian-exponent-scale",
        type=float,
        default=1.0,
        help="multiplies the exponent of the top-surface laser gaussian; "
        ">1 narrows the assumed source, <1 broadens it",
    )
    parser.add_argument(
        "--physics-power",
        type=float,
        default=None,
        help="the single laser power [W] the PDE and boundary residuals are written "
        "against; the network never sees it, only the source term does. Defaults to "
        "the mean of the powers in the corpus",
    )
    args = parser.parse_args(argv)
    if args.align_curvature and args.align_every <= 0:
        parser.error("--align-curvature requires --align-every")
    if args.field_every > 0 and args.field_batch <= 0:
        parser.error("--field-batch must be positive")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    dtype = torch.float64 if args.double else torch.float32
    torch.set_default_dtype(dtype)
    device = resolve_device(args.device)
    seed_everything(args.seed)

    corpus = SimulationDataset.from_dir(
        args.data_dir,
        dtype=dtype,
        device=device,
        clip_below=PROPERTIES.ambient_temperature if CLIP_SUBAMBIENT else None,
        exclude_steps=args.exclude,
    )
    domain = corpus.domain
    max_power = corpus.max_power
    temperature_rise = corpus.temperature_rise(PROPERTIES.ambient_temperature)

    # The power the physics is pinned to. The corpus mean is the least arbitrary
    # single choice available: it is the power whose field the data term, which
    # averages over all seven, is closest to asking for.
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
    # One batch, drawn once and reused for every measurement, so the only thing
    # moving in the `align/` series is the parameters. Its generator is separate
    # from the training one: --align-every has to be an observer, and sharing the
    # stream would make the batches training draws depend on whether it is on.
    probe_batches = None
    if args.align_every > 0:
        probe_sampler = CPiMLPDataset(
            train_split,
            torch.Generator(device=device).manual_seed(args.seed + 1),
            physics_power=physics_power,
            domain=domain,
            gaussian_exponent_scale=args.gaussian_exponent_scale,
        )
        probe_batches = probe_sampler.batches(
            args.batch_data, args.batch_physics, args.batch_boundary
        )
    # Carried across measurements so each one can be compared with the last; see
    # utils._secant_metrics. None keeps the probe first-order only.
    probe_state = {} if (probe_batches is not None and args.align_curvature) else None
    # The same observer discipline for --field-every, on a third generator so that
    # neither training's stream nor the align probe's depends on whether this is
    # on. Only the labelled batch is drawn: the data term's variational derivative
    # needs a target to subtract, and needing one is also what pins both densities
    # to a single shared set of points -- which is the whole precondition for the
    # inner product between them meaning anything. See utils.field_alignment.
    field_probe = None
    if args.field_every > 0:
        field_sampler = CPiMLPDataset(
            train_split,
            torch.Generator(device=device).manual_seed(args.seed + 2),
            physics_power=physics_power,
            domain=domain,
            gaussian_exponent_scale=args.gaussian_exponent_scale,
        )
        field_probe = field_sampler.data(args.field_batch)

    model, architecture = build_model(
        domain,
        temperature_rise,
        physics_power,
        hidden_layers=tuple(args.hidden),
        gaussian_exponent_scale=args.gaussian_exponent_scale,
        activation=ACTIVATIONS[args.activation],
    )
    model = model.to(device=device, dtype=dtype)
    if args.init_from is not None:
        state = load_checkpoint(args.init_from, map_location=device)
        model.load_state_dict(state["model"])
        print(f"[setup] warm-started from {args.init_from} (val RMSE {state['val_rmse']:.3f} K)")
    # `peak_flux` is taken at the corpus maximum, not at `physics_power`, for the
    # same reason every other hyperparameter here is left alone: it is only a
    # non-dimensionalisation constant, and holding it equal to PiMLP's keeps the
    # two runs' loss components on one scale and directly comparable.
    scales = ResidualScales.characteristic(
        properties=PROPERTIES,
        temperature_rise=temperature_rise,
        time_scale=float(domain.upper[3]),
        peak_flux=float(peak_laser_flux(max_power)),
    )
    weights = LossWeights(data=args.w_data, pde=args.w_pde, bc=args.w_bc, ic=args.w_ic)
    criterion = PINNLoss(PROPERTIES, weights=weights, scales=scales)

    learning_rate = resolve_lr(args)
    optimizer = build_optimizer(model.parameters(), args, learning_rate)
    use_lbfgs = args.optimizer == "lbfgs"
    # L-BFGS *requires* a fixed objective; adam merely allows one.
    freeze_batch = use_lbfgs or args.freeze_batch
    # L-BFGS estimates curvature from the gradients of previous steps, which is
    # only meaningful if they all come from the same function. So the physics
    # points -- normally resampled every iteration -- are drawn once and frozen,
    # and the LR schedule is dropped: the strong-Wolfe line search sets the step.
    scheduler = (
        None
        if use_lbfgs
        else torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.iterations)
    )
    fixed_batches = (
        sampler.batches(args.batch_data, args.batch_physics, args.batch_boundary)
        if freeze_batch
        else None
    )

    run_name = args.run_name or make_run_name(MODEL_NAME, args.tag)
    run_dir = resolve_run_dir(args.logdir, run_name)
    checkpoint_path = resolve_checkpoint_path(args.checkpoint, MODEL_NAME, run_name)
    best = BestCheckpoint(checkpoint_path, mode="min")
    writer = SummaryWriter(log_dir=str(run_dir))

    print(f"[setup] tensorboard run -> {run_dir}")
    print(f"[setup] checkpoint      -> {checkpoint_path}")
    print(f"[setup] device={device} dtype={dtype} params={count_parameters(model)}")
    print(f"[setup] lower={domain.lower.tolist()} upper={domain.upper.tolist()}")
    print(f"[setup] powers={corpus.powers.tolist()} W  T_rise={temperature_rise:.1f} K")
    print("[setup] P is NOT an input: the model sees (x, y, z, t) and must average over them")
    print(
        f"[setup] physics_power={physics_power:g} W "
        f"(the laser flux the PDE/BC residuals are written against)"
    )
    print(f"[setup] gaussian_exponent_scale={args.gaussian_exponent_scale:g}")
    print(f"[setup] activation={args.activation}")
    print(
        f"[setup] scales temperature={scales.temperature:.4g} K "
        f"pde={scales.pde:.4g} W/m^3 flux={scales.flux:.4g} W/m^2"
    )
    print(f"[setup] train={len(train_split)} val={len(val_split)}")

    progress = tqdm(
        range(1, args.iterations + 1),
        desc="train",
        unit="it",
        disable=args.no_progress,
        dynamic_ncols=True,
    )
    for iteration in progress:
        model.train()

        # Measured before the step, so the geometry reported is the one at the
        # parameters this iteration is about to move away from.
        if probe_batches is not None and (
            iteration % args.align_every == 0 or iteration == 1
        ):
            _, probe_components = criterion(model, **probe_batches)
            alignment = gradient_alignment(
                probe_components, model.parameters(), weights, previous=probe_state
            )
            for name, value in alignment.items():
                writer.add_scalar(f"{alignment_group(name)}/{name}", value, iteration)
            cosines = " ".join(
                f"{key.removeprefix('cos_')}={alignment[key]:+.3f}"
                for key in ("cos_data_pde", "cos_data_bc", "cos_data_ic", "cos_data_physics")
                if key in alignment
            )
            norms = " ".join(
                f"{term}={alignment[f'gnorm_{term}']:.2e}"
                for term in ("data", "pde", "bc", "ic")
                if f"gnorm_{term}" in alignment
            )
            ratio = alignment.get("norm_ratio_physics_data")
            progress.write(
                f"[align {iteration:6d}] cos {cosines} | |g| {norms}"
                + ("" if ratio is None else f" | w|g| phys/data={ratio:.3e}")
            )
            # Absent on the first measurement, which has nothing to difference
            # against, and whenever the step moved nothing.
            curvature = " ".join(
                f"{term}={alignment[f'curv_{term}']:+.2e}"
                for term in ("data", "pde", "bc", "ic")
                if f"curv_{term}" in alignment
            )
            if curvature:
                pair = alignment.get("cos_y_data_pde")
                total = alignment.get("curv_total")
                progress.write(
                    f"[curv  {iteration:6d}] sTy {curvature}"
                    + ("" if total is None else f" | total={total:+.2e}")
                    + ("" if pair is None else f" | cos_y(data,pde)={pair:+.3f}")
                    + f" | |s|={alignment.get('snorm', 0.0):.2e}"
                )

        # Measured before the step for the same reason, and reported separately
        # from `align/` because it is a different question: not "where do the
        # terms want the parameters", but "where do they want the field".
        if field_probe is not None and (
            iteration % args.field_every == 0 or iteration == 1
        ):
            with torch.no_grad():
                predicted = model(field_probe.coords)
            field_gradients = {
                "data": data_field_gradient(
                    predicted, field_probe.temperature, scales.temperature
                ),
                "pde": pde_field_gradient(
                    model, field_probe.coords, PROPERTIES, scales.pde
                ),
            }
            field = field_alignment(field_gradients, weights)
            for name, value in field.items():
                writer.add_scalar(f"field/{name}", value, iteration)
            # The scalars say how concentrated each density is; the histograms show
            # what it is concentrated into. Both are logged, the second on a log
            # magnitude, because a density spanning six decades is a flat bar at
            # zero with an invisible tail when it is binned linearly -- and the
            # tail is the entire question being asked of the PDE term.
            for term, vector in field_gradients.items():
                writer.add_histogram(f"field/g_{term}", vector, iteration)
                magnitude = vector.abs()
                nonzero = magnitude[magnitude > 0]
                if nonzero.numel():
                    writer.add_histogram(
                        f"field/log10_abs_g_{term}", nonzero.log10(), iteration
                    )
            cosines = " ".join(
                f"{key.removeprefix('cos_')}={field[key]:+.3f}"
                for key in ("cos_data_pde",)
                if key in field
            )
            norms = " ".join(
                f"{term}={field[f'rms_{term}']:.2e}"
                for term in ("data", "pde")
                if f"rms_{term}" in field
            )
            ratio = field.get("norm_ratio_pde_data")
            progress.write(
                f"[field {iteration:6d}] cos {cosines} | rms {norms}"
                + ("" if ratio is None else f" | w rms pde/data={ratio:.3e}")
            )
            # The peakiness check. `part` near 1 means the density is spread over
            # the probe points; near 0 means a handful of them are the whole
            # measurement, and the cosine above is then about those points rather
            # than about the field.
            peaks = " | ".join(
                f"{term} max/rms={field[f'peak_ratio_{term}']:.1f} "
                f"part={field[f'participation_{term}']:.4f} "
                f"top1%={field[f'top1pct_{term}']:.3f}"
                for term in ("data", "pde")
                if f"peak_ratio_{term}" in field
            )
            if peaks:
                progress.write(f"[peak  {iteration:6d}] {peaks}")

        batches = fixed_batches or sampler.batches(
            args.batch_data, args.batch_physics, args.batch_boundary
        )
        parts: dict = {}

        def closure():
            optimizer.zero_grad(set_to_none=True)
            total, components = criterion(model, **batches)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            parts.clear()
            parts.update(components)
            return total

        if use_lbfgs:
            # L-BFGS re-evaluates the closure several times per step to run its
            # line search, so it -- not the caller -- drives the loop.
            total = optimizer.step(closure)
        else:
            total = closure()
            optimizer.step()
            scheduler.step()
        components = parts

        # .item() synchronises with the GPU, so only pull the scalars we log.
        if iteration % args.scalar_every == 0 or iteration == 1:
            total_value = total.detach().item()
            writer.add_scalar("loss/total", total_value, iteration)
            for name, value in components.items():
                writer.add_scalar(f"loss/{name}", value.detach().item(), iteration)
            current_lr = learning_rate if scheduler is None else scheduler.get_last_lr()[0]
            writer.add_scalar("lr", current_lr, iteration)
            progress.set_postfix(loss=f"{total_value:.3e}", best=f"{best.best:.1f}K")

        if iteration % args.log_every == 0 or iteration == 1:
            model.eval()
            rmse, worst = evaluate(model, val_split)
            writer.add_scalar("val/rmse", rmse, iteration)
            writer.add_scalar("val/max_error", worst, iteration)

            parts = " ".join(
                f"{name}={value.detach().item():.3e}" for name, value in components.items()
            )
            progress.write(
                f"[{iteration:6d}] total={total.detach().item():.4e} {parts} "
                f"| val_rmse={rmse:7.3f}K val_max={worst:8.3f}K lr={learning_rate if scheduler is None else scheduler.get_last_lr()[0]:.2e}"
            )
            improved = best.update(
                rmse,
                {
                    "model": model.state_dict(),
                    "architecture": architecture,
                    "bounds": domain.bounds.detach().cpu(),
                    "val_rmse": rmse,
                    "properties": PROPERTIES,
                    "scales": scales,
                    "weights": weights,
                },
                step=iteration,
            )
            if improved:
                progress.set_postfix(
                    loss=f"{total.detach().item():.3e}", best=f"{best.best:.1f}K"
                )

    progress.close()
    writer.add_hparams(
        {
            "optimizer": args.optimizer,
            "lr": learning_rate,
            "iterations": args.iterations,
            "hidden": str(tuple(args.hidden)),
            "activation": args.activation,
            "batch_data": args.batch_data,
            "batch_physics": args.batch_physics,
            "batch_boundary": args.batch_boundary,
            "w_data": weights.data,
            "w_pde": weights.pde,
            "w_bc": weights.bc,
            "w_ic": weights.ic,
            "gaussian_exponent_scale": args.gaussian_exponent_scale,
            "physics_power": physics_power,
        },
        {"hparam/val_rmse": best.best},
    )
    writer.close()
    print(f"[done] best val RMSE {best.best:.3f} K -> {checkpoint_path}")
    print(f"[done] tensorboard --logdir {args.logdir}")
