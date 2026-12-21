"""Predict QUBE pipeline memory consumption from basis dimensions.

Companion to the algebraic memory analysis in Paper I §6 — analogous to
ECLIPSE_Memory.f90 but covering both QUBE pipeline paths.

Two paths are supported:

- **harmonic**: Tegmark-style V projection + SMW kernel. Persistent state
  is dominated by ``L`` (n_pix²), ``V_N_inv`` (n_modes × n_pix), and
  ``V_Ninv_VT`` (n_modes²).
- **pixel-direct**: Gjerløw-style direct pixel-space C^{-1}. No V, no
  SMW. Persistent state is dominated by ``Cov_T`` (Core retains it; Core
  only nullifies ``noise_cov1`` for non-pixel-direct modes) and
  ``basis._N`` (asfortranarray F-order copy).

The no-basis traditional path is not modelled here. Its Fisher->Spectra
handoff (ADR-0016) aliases the live Fisher's C^{-1} and retained N rather
than re-reading them from disk, so Spectra's covariance footprint is one
n_pix² array lighter than the old disk round-trip, not heavier.

For each path the calculator splits stage cost into:

- **Persistent state** at stage exit (audit-backed, ~1% accurate at the
  calibration points below).
- **Transient state** at stage peak (modelled where the algebra is
  known; assumed simultaneously alive at the peak — conservative when
  transients fire sequentially).

``StageBudget.peak_bytes = persistent_bytes + Σ transient_bytes``.

The retained binned-derivative cache is modelled on the pixel-direct
path via ``PixelDirectBudgetConfig.cache_derivatives`` (default False,
matching ``Fisher``'s own default). Allocator overhead, BLAS workspace,
and the harmonic-path derivative cache (queue item E) are not modelled.
Expect ~5–10% allocator/BLAS slack at production scale, and an additive
Python/numpy overhead floor (~0.2–0.5 GiB) that dominates at small
``n_pix``.

Calibration points:

- **Harmonic** at eclipse-QU (n_pix=59136, n_modes=33274, lmax_signal=256,
  lmax=128; mem_eclipse_qu_20114986.out, commit d11ab0b):
  basis_setup persistent 57.21 GiB predicted vs 57.80 GiB measured;
  basis_setup peak 112.6 GiB predicted vs 113.2 GiB measured.
- **Pixel-direct** at QU_nside64 fsky=0.1 (n_pix=9800, lmax=128,
  basis_lmax=256 default → switch implicit; mem_nc_20103507.out, commit
  ccabffd): basis_setup persistent (above covariance) 1.43 GiB predicted
  vs 1.44 GiB measured.
- **Pixel-direct fisher_run peak** at fsky=0.1, isolated single-cell
  processes on Galileo100 (2026-08-26 re-run, above baseline RSS):
  QU/64 15.74 GiB predicted vs 17.54 GiB measured uncached (0.90), and
  28.62 GiB predicted vs 28.69 GiB measured with
  ``cache_derivatives=True`` (1.00); T/64 3.04 vs 3.00 GiB cached.
  Cells below n_pix ≈ 2400 are baseline- and allocator-dominated and
  carry no calibration information.
- **Pixel-direct fisher_run peak under a filter** at T/64 fsky=0.1
  (n_pix=4900, rank=3920, cached, one process on a 4-core Linux
  container, 2026-12-21, ``benchmark_memory_scaling.py --filter``, above
  baseline RSS): projector with ``Q_removed`` 2.10 GiB predicted vs
  2.07 GiB measured; graded 2.21 GiB predicted vs 2.18 GiB measured. The
  harmonic path's filter terms are modelled, not measured.
"""

from dataclasses import dataclass, field
from typing import Literal

GIBIBYTE: int = 1024**3
_BYTES_PER_DOUBLE: int = 8

FilterKind = Literal["projector", "graded"]


def _check_filter(config: "BudgetConfig | PixelDirectBudgetConfig") -> None:
    if config.working_dim is not None and not 0 < config.working_dim <= config.n_pix:
        raise ValueError(
            f"working_dim={config.working_dim} must be in 1..n_pix={config.n_pix}"
        )
    if config.filter_kind not in (None, "projector", "graded"):
        raise ValueError(
            f"filter_kind={config.filter_kind!r} must be None, 'projector' or 'graded'"
        )
    if config.carries_q_removed and (
        not config.has_filter or config.filter_kind == "graded"
    ):
        raise ValueError("carries_q_removed needs a projector: only one has Q_removed")


def _filter_terms(config: "BudgetConfig | PixelDirectBudgetConfig") -> dict[str, int]:
    """Dense factors of the ``Filter`` record, alive from before the first stage."""
    if not config.has_filter:
        return {}
    column = config.n_pix * _BYTES_PER_DOUBLE
    terms = {"W (filter basis, held all run)": column * config.r}
    if config.filter_kind == "graded":
        terms["U (graded filter range basis, held all run)"] = column * config.r
    if config.carries_q_removed:
        terms["Q_removed (removed subspace, rank 0 only)"] = column * (
            config.n_pix - config.r
        )
    return terms


@dataclass(frozen=True)
class BudgetConfig:
    """Inputs to the QUBE harmonic-path budget.

    n_pix: total pixel count (2 × n_pix_observed for QU spin-2;
        n_pix_observed for T spin-0; sum for TQU). This is the *pointing*
        count: it sizes the V build and the pixel-space buffers even under a
        filter.
    working_dim: dimension every restricted object carries, i.e. the filter's
        rank. None means ``n_pix``: no filter, or an invertible one when
        ``filter_kind`` is set. The dense stages
        (Cholesky of N, V_N_inv, the SMW solves) scale with this, while the V
        build and S_fixed are still born at ``n_pix``, so a filtered run peaks
        with both alive.
    filter_kind: None, "projector" or "graded" (``Filter.is_projector``). A
        filter keeps ``W``, ``n_pix × rank``; a graded one keeps a separate
        ``U`` of the same shape, which for a projector is ``W`` itself. None
        with ``working_dim < n_pix`` is budgeted as a projector; None at full
        rank means no filter.
    carries_q_removed: True adds the projector's ``Q_removed``,
        ``n_pix × (n_pix − rank)``. ``Filter.from_deprojection`` and ``&``
        always keep it, ``from_operator`` keeps it for a projector and
        ``from_subspace`` never does. Only MPI rank 0 holds it, so leave it
        False when budgeting the other ranks.
    n_modes: total mode count after V projection. The calculator does not
        derive this from lmax_signal because mode counting depends on spin
        and m=0 exclusions.
    lmax_signal: signal-cov ceiling (Layer A; max ℓ in V), not the
        parameter-grid lmax.
    lmax: inference window upper (Layer B). None or equal to ``lmax_signal``
        disables the switch optimisation. Below ``lmax_signal`` activates
        ``_compute_effective_noise`` and adds ``T`` (separate from
        ``V_Ninv_VT``) plus ``S_fixed`` and the corr intermediate to
        basis_setup.
    release_pixel_projector: True matches PR #16's Fisher path (V freed
        after SMW build). False reproduces the legacy keep-V behaviour.
    """

    n_pix: int
    n_modes: int
    lmax_signal: int
    lmax: int | None = None
    release_pixel_projector: bool = True
    working_dim: int | None = None
    filter_kind: FilterKind | None = None
    carries_q_removed: bool = False

    def __post_init__(self) -> None:
        if self.n_pix <= 0:
            raise ValueError(f"n_pix must be positive (got {self.n_pix})")
        _check_filter(self)
        if self.n_modes <= 0:
            raise ValueError(f"n_modes must be positive (got {self.n_modes})")
        if self.lmax_signal <= 0:
            raise ValueError(f"lmax_signal must be positive (got {self.lmax_signal})")
        if self.lmax is not None and self.lmax > self.lmax_signal:
            raise ValueError(f"lmax={self.lmax} exceeds lmax_signal={self.lmax_signal}")

    @property
    def has_switch(self) -> bool:
        return self.lmax is not None and self.lmax < self.lmax_signal

    @property
    def r(self) -> int:
        """Working dimension: the filter's rank, or ``n_pix`` unfiltered."""
        return self.n_pix if self.working_dim is None else self.working_dim

    @property
    def has_filter(self) -> bool:
        return self.filter_kind is not None or self.r < self.n_pix


@dataclass(frozen=True, kw_only=True)
class PixelDirectBudgetConfig:
    """Inputs to the QUBE pixel-direct path budget.

    Keyword-only: ``lmax_signal`` became optional after it stopped feeding
    any term, and reordering a positional signature around it would let an
    old four-argument call silently rebind n_bins to a multipole.

    n_pix: total pixel count (same convention as BudgetConfig): the pointing
        count, which still sizes the kernel buffers under a filter.
    working_dim, filter_kind, carries_q_removed: the filter, as in
        ``BudgetConfig``. The kernel output
        and the scratch buffer stay ``n_pix²``; every solve, inverse and
        cached derivative shrinks to ``working_dim²``.
    lmax_signal: signal-cov ceiling (Layer A). Optional, and read by nothing
        except the table header, where it is echoed as provenance for a saved
        run. The pixel-direct path carries the high-ℓ signal in pixel space,
        so a narrower inference window changes no term in this budget (Core
        resolves the path before building S_fixed, so no S_fixed buffer is
        ever allocated here).
    n_bins: number of bandpower bins in the analysis. Drives the
        per-parameter ``cinv_times_dcb`` dict size during fisher_run.
    n_params: number of derivative parameters. ``n_bins × n_spectra`` in
        practice (e.g. n_bins=6 × 3 spectra = 18 at eclipse-QU). Used for
        the empirical fisher_run derivative-product transient.
    cache_derivatives: True mirrors ``Fisher(cache_derivatives=True)``:
        the binned derivatives are built once and retained from the
        fisher derivative-cache stage through Spectra, adding
        ``n_params × n_pix²``. Defaults to False to match Fisher's own
        default. The term is an upper bound — measured cache cost at
        QU/64 fsky=0.1 was 11.8 GiB against the modelled 13.2 GiB —
        consistent with the ceiling convention used for the pixel
        Spectra transient.
    """

    n_pix: int
    n_bins: int
    n_params: int
    cache_derivatives: bool = False
    lmax_signal: int | None = None
    working_dim: int | None = None
    filter_kind: FilterKind | None = None
    carries_q_removed: bool = False

    def __post_init__(self) -> None:
        if self.n_pix <= 0:
            raise ValueError(f"n_pix must be positive (got {self.n_pix})")
        _check_filter(self)
        if self.lmax_signal is not None and self.lmax_signal <= 0:
            raise ValueError(f"lmax_signal must be positive (got {self.lmax_signal})")
        if self.n_bins <= 0:
            raise ValueError(f"n_bins must be positive (got {self.n_bins})")
        if self.n_params <= 0:
            raise ValueError(f"n_params must be positive (got {self.n_params})")

    @property
    def r(self) -> int:
        """Working dimension: the filter's rank, or ``n_pix`` unfiltered."""
        return self.n_pix if self.working_dim is None else self.working_dim

    @property
    def has_filter(self) -> bool:
        return self.filter_kind is not None or self.r < self.n_pix


@dataclass
class StageBudget:
    """Memory cost for one pipeline stage."""

    name: str
    persistent: dict[str, int] = field(default_factory=dict)
    transient: dict[str, int] = field(default_factory=dict)

    @property
    def persistent_bytes(self) -> int:
        return sum(self.persistent.values())

    @property
    def transient_bytes(self) -> int:
        return sum(self.transient.values())

    @property
    def peak_bytes(self) -> int:
        return self.persistent_bytes + self.transient_bytes


@dataclass
class QUBEBudget:
    """Full pipeline budget across all four QUBE stages."""

    config: BudgetConfig | PixelDirectBudgetConfig
    stages: list[StageBudget]
    path: Literal["harmonic", "pixel_direct"] = "harmonic"

    @property
    def lifetime_peak_bytes(self) -> int:
        return max(s.peak_bytes for s in self.stages)

    def stage(self, name: str) -> StageBudget:
        for s in self.stages:
            if s.name == name:
                return s
        raise KeyError(f"unknown stage {name!r}")

    def format_table(self) -> str:
        return _format_table(self)


def predict_qube_budget(config: BudgetConfig) -> QUBEBudget:
    pix_sq = config.n_pix * config.n_pix * _BYTES_PER_DOUBLE
    mode_sq = config.n_modes * config.n_modes * _BYTES_PER_DOUBLE
    mode_pix = config.n_modes * config.n_pix * _BYTES_PER_DOUBLE
    # Restricted counterparts. Without a filter r == n_pix and every term
    # below collapses to the unfiltered one, so the calibrated numbers are
    # unchanged. The filter terms are modelled, not measured on this path.
    work_sq = config.r * config.r * _BYTES_PER_DOUBLE
    mode_work = config.n_modes * config.r * _BYTES_PER_DOUBLE
    filter_terms = _filter_terms(config)

    covariance_setup = StageBudget(
        name="covariance_setup",
        persistent={"Cov_T": work_sq, **filter_terms},
        transient={
            "Cov_T (asfortranarray copy on read)": pix_sq,
            **(
                {
                    "N (unrestricted, alive during restriction)": pix_sq,
                    "W^T N intermediate": config.r * config.n_pix * _BYTES_PER_DOUBLE,
                }
                if config.has_filter
                else {}
            ),
        },
    )

    basis_persistent: dict[str, int] = {
        "L (Cholesky factor of N, in-place)": work_sq,
        "V_N_inv": mode_work,
        "V_Ninv_VT (M kernel)": mode_sq,
        **filter_terms,
    }
    if config.has_switch:
        # _noise_cov_T diverges from _V_Ninv_VT only on the switch path; the
        # no-switch path aliases the buffer (harmonic.py:322).
        basis_persistent["T (noise-bias kernel, switch path)"] = mode_sq
    if not config.release_pixel_projector:
        basis_persistent["V (pixel projector)"] = mode_work

    basis_transient: dict[str, int] = {}
    if config.release_pixel_projector:
        basis_transient["V (transient before release)"] = mode_work
    if config.has_filter:
        # V is built over all pointings and restricted afterwards, so both
        # shapes are alive across the V W Σ product.
        basis_transient["V (unrestricted, alive during V W Σ)"] = mode_pix
    if config.has_switch:
        # S_fixed is born n × n and restricted before it reaches the basis.
        basis_transient["S_fixed (switch optimisation)"] = pix_sq
        if config.has_filter:
            basis_transient["S_fixed (restricted copy)"] = work_sq
        basis_transient["corr intermediate (V_N_inv @ S_fixed)"] = mode_work

    basis_setup = StageBudget(
        name="basis_setup",
        persistent=basis_persistent,
        transient=basis_transient,
    )

    fisher_run = StageBudget(
        name="fisher_run",
        persistent=dict(basis_persistent),
    )

    spectra_persistent = dict(basis_persistent)
    spectra_persistent["noise_cov_T (Spectra)"] = mode_sq
    spectra_run = StageBudget(
        name="spectra_run",
        persistent=spectra_persistent,
    )

    return QUBEBudget(
        config=config,
        stages=[covariance_setup, basis_setup, fisher_run, spectra_run],
        path="harmonic",
    )


def predict_pixel_direct_budget(config: PixelDirectBudgetConfig) -> QUBEBudget:
    """Predict QUBE memory budget on the pixel-direct path."""
    pix_sq = config.n_pix * config.n_pix * _BYTES_PER_DOUBLE
    # The kernel still points at every active pixel, so its output and scratch
    # buffer stay n_pix²; everything solved or cached shrinks to r². Without a
    # filter the two are equal and the calibrated numbers are unchanged.
    work_sq = config.r * config.r * _BYTES_PER_DOUBLE
    filter_terms = _filter_terms(config)

    covariance_setup = StageBudget(
        name="covariance_setup",
        persistent={
            "Cov_T (Core retains; not nullified for pixel-direct)": work_sq,
            **filter_terms,
        },
        transient={
            "Cov_T (asfortranarray copy on read)": pix_sq,
            **(
                {"N (unrestricted, alive during restriction)": pix_sq}
                if config.has_filter
                else {}
            ),
        },
    )

    # basis_setup adds one pix_sq term above covariance_setup: the
    # structural asfortranarray F-order copy at base.py:170. Core resolves
    # method="auto" before the S_fixed branch, so the pixel-direct path
    # never allocates the fixed-multipole signal matrix.
    basis_persistent: dict[str, int] = {
        "Cov_T (carried from covariance_setup)": work_sq,
        **filter_terms,
    }
    if not config.has_filter:
        # restrict() returns F-order, so under a filter basis._N aliases Cov_T.
        basis_persistent["basis._N (asfortranarray F-order copy)"] = work_sq
    basis_setup = StageBudget(name="basis_setup", persistent=basis_persistent)

    # fisher_run: C_inv (full pixel-space inverse) plus the cinv_times_dcb
    # dict of n_params dense n_pix² products held through trace_loop.
    fisher_persistent = dict(basis_persistent)
    fisher_persistent["_direct_pix_buffer (lazy on first derivative)"] = pix_sq
    if config.cache_derivatives:
        # Built in fisher.compute.derivative_cache and held through Spectra,
        # so it is persistent from this stage on rather than transient.
        fisher_persistent["binned derivative cache (retained for Spectra)"] = (
            config.n_params * work_sq
        )
    fisher_transient = {
        "C_inv (basis_manager.get_projected_inverse)": work_sq,
        "cinv_times_dcb (n_params dense pixel matrices)": config.n_params * work_sq,
    }
    if config.has_filter:
        # Each bin's kernel output is born n × n and conjugated to r × r. The
        # n × n buffer is the one _direct_pix_buffer already counts.
        fisher_transient["conjugation intermediate (W^T dC)"] = (
            config.r * config.n_pix * _BYTES_PER_DOUBLE
        )
    fisher_run = StageBudget(
        name="fisher_run",
        persistent=fisher_persistent,
        transient=fisher_transient,
    )

    # Spectra noise-bias path: noise_cov_w = C_bar_inv @ N_bar @ C_bar_inv
    # is n_pix² in pixel-direct (no compression to compress to). Per-bin
    # derivative products are recomputed from C_inv and dC_b similarly to
    # Fisher — same transient shape but bounded by spectra parameter count.
    spectra_persistent = dict(fisher_persistent)
    spectra_persistent["noise_cov_w (Spectra)"] = work_sq
    # Spectra recomputes derivatives when cache_derivatives=False — peak
    # transient empirically scales with n_bins (per-bin C^{-1} dC products
    # held during the inner loop). The ceiling here over-predicts measured
    # spectra peaks by ~20% at production scales; that's the acceptable
    # bound for cluster sizing.
    spectra_run = StageBudget(
        name="spectra_run",
        persistent=spectra_persistent,
        transient={
            "C_inv per parameter point": work_sq,
            "per-bin C^{-1} dC products": config.n_bins * work_sq,
        },
    )

    return QUBEBudget(
        config=config,
        stages=[covariance_setup, basis_setup, fisher_run, spectra_run],
        path="pixel_direct",
    )


def _format_bytes(b: int) -> str:
    return f"{b / GIBIBYTE:9.2f} GiB"


def _format_table(budget: QUBEBudget) -> str:
    cfg = budget.config
    kind = cfg.filter_kind or "projector"
    rank = f"  rank={cfg.r}  filter={kind}" if cfg.has_filter else ""
    if isinstance(cfg, BudgetConfig):
        switch_str = f"lmax={cfg.lmax}" if cfg.lmax is not None else "no switch"
        header = (
            f"  n_pix={cfg.n_pix}{rank}  n_modes={cfg.n_modes}"
            f"  lmax_signal={cfg.lmax_signal}"
            f"  {switch_str}  release_V={cfg.release_pixel_projector}"
        )
    else:
        ceiling = "" if cfg.lmax_signal is None else f"  lmax_signal={cfg.lmax_signal}"
        header = (
            f"  n_pix={cfg.n_pix}{rank}{ceiling}"
            f"  n_bins={cfg.n_bins}  n_params={cfg.n_params}"
            f"  cache_derivatives={cfg.cache_derivatives}"
        )
    lines = [
        f"QUBE memory budget [{budget.path}]",
        header,
        "",
    ]
    name_width = 48
    for stage in budget.stages:
        lines.append(
            f"[{stage.name}]  persistent={_format_bytes(stage.persistent_bytes)}"
            f"  peak={_format_bytes(stage.peak_bytes)}"
        )
        if stage.persistent:
            lines.append("  persistent:")
            for term, sz in stage.persistent.items():
                lines.append(f"    {term:<{name_width}}{_format_bytes(sz)}")
        if stage.transient:
            lines.append("  transient (live at stage peak):")
            for term, sz in stage.transient.items():
                lines.append(f"    {term:<{name_width}}{_format_bytes(sz)}")
        lines.append("")
    lines.append(
        f"Lifetime peak: {_format_bytes(budget.lifetime_peak_bytes)}"
        " (above baseline RSS: interpreter + imports ~0.26 GiB, plus this"
        " run's own input maps and covariance)"
    )
    excludes = "Excludes: BLAS scratch, allocator overhead"
    if isinstance(cfg, BudgetConfig):
        excludes += ", derivative_cache transient (~5 × n_modes² × 8 B at eclipse-QU)"
    lines.append(excludes + ".")
    return "\n".join(lines)


def _main() -> None:  # pragma: no cover - CLI entry point
    import argparse

    parser = argparse.ArgumentParser(
        description="Predict QUBE pipeline memory consumption from basis dimensions",
    )
    parser.add_argument(
        "--path",
        choices=["harmonic", "pixel_direct"],
        default="harmonic",
        help="QUBE pipeline path to model",
    )
    parser.add_argument(
        "--n-pix", type=int, required=True, help="total pixel count (Q+U for spin-2)"
    )
    parser.add_argument(
        "--working-dim",
        type=int,
        default=None,
        help="filter rank: the dimension of every restricted object. Omit for "
        "an unfiltered run, where it equals --n-pix",
    )
    parser.add_argument(
        "--filter-kind",
        choices=["projector", "graded"],
        default=None,
        help="kind of filter; a graded one keeps U next to W. Needed for a "
        "full-rank filter; a lower --working-dim alone means projector",
    )
    parser.add_argument(
        "--carries-q-removed",
        action="store_true",
        help="the projector keeps its removed subspace (from_deprojection, "
        "from_operator, &): adds n_pix × (n_pix − rank), on MPI rank 0 only",
    )
    parser.add_argument(
        "--lmax-signal",
        type=int,
        default=None,
        help="signal-cov ceiling (Layer A); required for --path harmonic, "
        "provenance only for --path pixel_direct",
    )
    # Harmonic-only
    parser.add_argument(
        "--n-modes", type=int, default=None, help="(harmonic) total mode count after V"
    )
    parser.add_argument(
        "--lmax",
        type=int,
        default=None,
        help="(harmonic) inference window upper (Layer B); omit to disable switch",
    )
    parser.add_argument(
        "--keep-pixel-projector",
        action="store_true",
        help="(harmonic) legacy: do not release V after SMW build",
    )
    # Pixel-direct only
    parser.add_argument(
        "--n-bins", type=int, default=None, help="(pixel_direct) number of bandpower bins"
    )
    parser.add_argument(
        "--n-params",
        type=int,
        default=None,
        help="(pixel_direct) total derivative parameter count",
    )
    parser.add_argument(
        "--cache-derivatives",
        action="store_true",
        help="(pixel_direct) Fisher(cache_derivatives=True): retain the binned"
        " derivative cache through Spectra (adds n_params × n_pix²)",
    )
    args = parser.parse_args()

    if args.path == "harmonic":
        if args.lmax_signal is None:
            parser.error("--lmax-signal is required for --path harmonic")
        if args.n_modes is None:
            parser.error("--n-modes is required for --path harmonic")
        config = BudgetConfig(
            n_pix=args.n_pix,
            n_modes=args.n_modes,
            lmax_signal=args.lmax_signal,
            lmax=args.lmax,
            release_pixel_projector=not args.keep_pixel_projector,
            working_dim=args.working_dim,
            filter_kind=args.filter_kind,
            carries_q_removed=args.carries_q_removed,
        )
        print(predict_qube_budget(config).format_table())
    else:
        if args.n_bins is None or args.n_params is None:
            parser.error("--n-bins and --n-params are required for --path pixel_direct")
        config = PixelDirectBudgetConfig(
            n_pix=args.n_pix,
            lmax_signal=args.lmax_signal,
            n_bins=args.n_bins,
            n_params=args.n_params,
            cache_derivatives=args.cache_derivatives,
            working_dim=args.working_dim,
            filter_kind=args.filter_kind,
            carries_q_removed=args.carries_q_removed,
        )
        print(predict_pixel_direct_budget(config).format_table())


if __name__ == "__main__":
    _main()
