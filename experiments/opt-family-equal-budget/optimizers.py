"""The five optimizer arms: two written here (Lion, Muon with AdamW elsewhere), three from PyTorch.

Lion and Muon were read in the papers' HTML on 2026-12-20, the AdamW rule in the axis survey
(`research/axes/04-optimizers/README.md`, Foundations), the PyTorch rules in the installed source.

Lion (Chen et al., arXiv 2302.06675, Algorithm 2 in appendix A; Program 1 in section 1 is the same rule):
    c_t     = beta1 * m_{t-1} + (1 - beta1) * g_t
    theta_t = theta_{t-1} - eta_t * (sign(c_t) + lambda * theta_{t-1})
    m_t     = beta2 * m_{t-1} + (1 - beta2) * g_t
Section 5 gives the defaults beta1 = 0.9, beta2 = 0.99. sign(0) is 0 here, so a coordinate whose c_t is
exactly zero only decays.

Muon (Liu et al., arXiv 2502.16982), for a matrix W of shape A x B:
    M_t = mu * M_{t-1} + G_t                                                  (equation 1)
    O_t = NewtonSchulz(mu * M_t + G_t)                                        (equation 1 with footnote 1)
    X_0 = M / ||M||_F,  X_k = a X_{k-1} + b (X_{k-1} X_{k-1}^T) X_{k-1} + c (X_{k-1} X_{k-1}^T)^2 X_{k-1}
        with (a, b, c) = (3.4445, -4.7750, 2.0315) and N = 5                  (equation 2)
    W_t = W_{t-1} - eta_t * (0.2 * sqrt(max(A, B)) * O_t + lambda * W_{t-1})  (equation 4)
Section 2.2 states that with the 0.2 * sqrt(max(A, B)) factor Muon reuses the learning rate and weight
decay tuned for AdamW, which is why one learning rate drives both rules of `MuonWithAdamW`. The norm in
X_0 is floored at `NORM_FLOOR`, as `torch.optim.Muon` does, so that a zero input maps to zero.

The iteration is an odd polynomial of X, so it keeps the singular vectors of its input and maps each
singular value s to p(p(p(p(p(s))))) with p(x) = a x + b x^3 + c x^5. Five steps do not converge to 1:
they bring every singular value of X_0 above `SINGULAR_VALUE_FLOOR` to within `ORTHOGONALITY_TOLERANCE`
of 1 and leave smaller ones below it. `verify` measures both statements.

AdamW inside `MuonWithAdamW`, as the survey writes it from arXiv 1412.6980 and arXiv 1711.05101, and
held equal to `torch.optim.AdamW` by `verify`:
    m_t = beta1 * m_{t-1} + (1 - beta1) * g_t,   v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
    theta_t = theta_{t-1} - eta_t * (m_t / (1 - beta1^t) / (sqrt(v_t / (1 - beta2^t)) + eps)
                                     + lambda * theta_{t-1})

From PyTorch 2.11.0, with the rule read in the installed source: `torch.optim.AdamW` through the lab's
`build_optimizer`; `torch.optim.SGD` with Nesterov momentum (b_t = mu * b_{t-1} + g_t, step along
g_t + mu * b_t, the survey's form, held by a hand-computed check in `verify`); `torch.optim.Adafactor`,
whose learning rate is not a step size but the cap of the relative step, rho_t = min(lr, 1 / sqrt(t)),
applied as max(eps2, RMS(theta)) * rho_t.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import nn

from llmlab.config import ModelConfig, TrainConfig
from llmlab.models.gpt import GPT
from llmlab.train import build_optimizer

NEWTON_SCHULZ_STEPS = 5
NEWTON_SCHULZ_STEPS_MAX = 16
NEWTON_SCHULZ_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
NORM_FLOOR = 1e-7
MATCH_ADAMW_RMS = 0.2
HIDDEN_MATRICES_PER_BLOCK = 4
RULE_MUON = "muon"
RULE_ADAMW = "adamw"

SINGULAR_VALUE_FLOOR = 0.005
ORTHOGONALITY_TOLERANCE = 0.32
POLYNOMIAL_TOLERANCE = 2e-4
ADAMW_PARITY_TOLERANCE = 1e-6
MUON_PARITY_RELATIVE_TOLERANCE = 0.02
HAND_TOLERANCE = 1e-6
PARITY_STEPS = 5
SCALAR_GRID_POINTS = 2000
CHECK_SEED = 20261220

ARM_SGD = "sgd-nesterov"
ARM_ADAMW = "adamw"
ARM_ADAFACTOR = "adafactor"
ARM_LION = "lion"
ARM_MUON = "muon-adamw"

Options = dict[str, float]
Builder = Callable[[nn.Module, TrainConfig, Options], torch.optim.Optimizer]


def decay_groups(parameters: list[nn.Parameter], weight_decay: float) -> list[dict]:
    """The lab's split: tensors of two or more dimensions decay, gains and biases do not."""
    return [
        {"params": [p for p in parameters if p.dim() >= 2], "weight_decay": weight_decay},
        {"params": [p for p in parameters if p.dim() < 2], "weight_decay": 0.0},
    ]


def newton_schulz(matrix: torch.Tensor, steps: int) -> torch.Tensor:
    """Equation 2 of arXiv 2502.16982: `steps` quintic iterations from the Frobenius-normalised input."""
    assert matrix.dim() == 2, f"Newton-Schulz orthogonalises a matrix, got {matrix.dim()} dimensions"
    assert 1 <= steps <= NEWTON_SCHULZ_STEPS_MAX, f"steps {steps} outside [1, {NEWTON_SCHULZ_STEPS_MAX}]"
    a, b, c = NEWTON_SCHULZ_COEFFICIENTS
    tall = matrix.size(0) > matrix.size(1)
    x = matrix.mT if tall else matrix
    x = x / x.norm().clamp(min=NORM_FLOOR)
    for _ in range(steps):
        gram = x @ x.mT
        polynomial = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, polynomial, x, beta=a)
    return x.mT if tall else x


class Lion(torch.optim.Optimizer):
    """Algorithm 2 of arXiv 2302.06675: the sign of an interpolation, with decoupled weight decay."""

    def __init__(self, params: list[dict], *, lr: float, beta1: float, beta2: float) -> None:
        assert lr >= 0.0, f"learning rate {lr} must be >= 0"
        assert 0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0, f"betas ({beta1}, {beta2}) outside [0, 1)"
        assert all("weight_decay" in group for group in params), "every Lion group names its weight decay"
        super().__init__(params, {"lr": lr, "beta1": beta1, "beta2": beta2})

    @torch.no_grad()
    def step(self, closure: None = None) -> None:
        assert closure is None, "Lion takes no closure: the training loop computes the gradient"
        for group in self.param_groups:
            rate, decay, beta1, beta2 = group["lr"], group["weight_decay"], group["beta1"], group["beta2"]
            for parameter in group["params"]:
                gradient = parameter.grad
                assert gradient is not None, "every parameter given to Lion needs a gradient at each step"
                state = self.state[parameter]
                if not state:
                    state["momentum"] = torch.zeros_like(parameter)
                momentum = state["momentum"]
                direction = momentum.mul(beta1).add_(gradient, alpha=1.0 - beta1).sign_()
                parameter.mul_(1.0 - rate * decay).add_(direction, alpha=-rate)
                momentum.mul_(beta2).add_(gradient, alpha=1.0 - beta2)


class MuonWithAdamW(torch.optim.Optimizer):
    """Muon (equations 1, 2 and 4 of arXiv 2502.16982) on its matrices, AdamW on every other tensor.

    Each parameter group names its rule. The training loop writes one learning rate into every group;
    the shape factor of equation 4 is applied inside the Muon step, so no group needs its own rate.
    """

    def __init__(
        self,
        matrices: list[nn.Parameter],
        others: list[nn.Parameter],
        *,
        lr: float,
        weight_decay: float,
        momentum: float,
        beta1: float,
        beta2: float,
        eps: float,
    ) -> None:
        assert all(p.dim() == 2 for p in matrices), "Muon is defined for matrices only"
        assert 0.0 <= momentum < 1.0, f"momentum {momentum} outside [0, 1)"
        groups = [
            {"params": matrices, "weight_decay": weight_decay, "rule": RULE_MUON},
            *({**group, "rule": RULE_ADAMW} for group in decay_groups(others, weight_decay)),
        ]
        groups = [group for group in groups if group["params"]]
        defaults = {"lr": lr, "momentum": momentum, "beta1": beta1, "beta2": beta2, "eps": eps}
        super().__init__(groups, defaults)

    @torch.no_grad()
    def step(self, closure: None = None) -> None:
        assert closure is None, "MuonWithAdamW takes no closure: the training loop computes the gradient"
        for group in self.param_groups:
            if group["rule"] == RULE_MUON:
                self._muon_step(group)
            else:
                assert group["rule"] == RULE_ADAMW, f"unknown rule {group['rule']!r}"
                self._adamw_step(group)

    def _muon_step(self, group: dict) -> None:
        rate, decay, momentum = group["lr"], group["weight_decay"], group["momentum"]
        for matrix in group["params"]:
            gradient = matrix.grad
            assert gradient is not None, "every matrix given to Muon needs a gradient at each step"
            state = self.state[matrix]
            if not state:
                state["momentum_buffer"] = torch.zeros_like(matrix)
            buffer = state["momentum_buffer"].mul_(momentum).add_(gradient)
            orthogonal = newton_schulz(gradient.add(buffer, alpha=momentum), NEWTON_SCHULZ_STEPS)
            shape_factor = MATCH_ADAMW_RMS * math.sqrt(max(matrix.shape))
            matrix.mul_(1.0 - rate * decay).add_(orthogonal, alpha=-rate * shape_factor)

    def _adamw_step(self, group: dict) -> None:
        rate, decay, eps = group["lr"], group["weight_decay"], group["eps"]
        beta1, beta2 = group["beta1"], group["beta2"]
        for parameter in group["params"]:
            gradient = parameter.grad
            assert gradient is not None, "every parameter given to AdamW needs a gradient at each step"
            state = self.state[parameter]
            if not state:
                state["step"] = 0
                state["first_moment"] = torch.zeros_like(parameter)
                state["second_moment"] = torch.zeros_like(parameter)
            state["step"] += 1
            first = state["first_moment"].lerp_(gradient, 1.0 - beta1)
            second = state["second_moment"].mul_(beta2).addcmul_(gradient, gradient, value=1.0 - beta2)
            first_correction = 1.0 - beta1 ** state["step"]
            second_correction = 1.0 - beta2 ** state["step"]
            denominator = (second.sqrt() / math.sqrt(second_correction)).add_(eps)
            parameter.mul_(1.0 - rate * decay).addcdiv_(first, denominator, value=-rate / first_correction)


def hidden_matrices(model: nn.Module) -> list[nn.Parameter]:
    """The two attention and two feed-forward matrices of every block: what Muon is given."""
    assert isinstance(model, GPT), "the hidden matrices are named for the lab's GPT only"
    matrices = [p for block in model.blocks for p in block.parameters() if p.dim() == 2]
    assert len(matrices) == HIDDEN_MATRICES_PER_BLOCK * len(model.blocks), (
        f"expected {HIDDEN_MATRICES_PER_BLOCK} matrices per block, found {len(matrices)} "
        f"in {len(model.blocks)} blocks: linear biases or a new layer changed the block"
    )
    return matrices


def _trainable(model: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _require_options(arm: str, options: Options, expected: set[str]) -> None:
    assert set(options) == expected, f"arm {arm!r} takes exactly {sorted(expected)}, got {sorted(options)}"


def build_sgd_nesterov(model: nn.Module, cfg: TrainConfig, options: Options) -> torch.optim.Optimizer:
    _require_options(ARM_SGD, options, {"momentum"})
    return torch.optim.SGD(
        decay_groups(_trainable(model), cfg.weight_decay),
        lr=cfg.learning_rate,
        momentum=options["momentum"],
        dampening=0.0,
        nesterov=True,
        maximize=False,
    )


def build_adamw(model: nn.Module, cfg: TrainConfig, options: Options) -> torch.optim.Optimizer:
    _require_options(ARM_ADAMW, options, set())
    return build_optimizer(model, cfg)


def build_adafactor(model: nn.Module, cfg: TrainConfig, options: Options) -> torch.optim.Optimizer:
    _require_options(ARM_ADAFACTOR, options, {"beta2_decay", "relative_step_floor", "clip_threshold"})
    return torch.optim.Adafactor(
        decay_groups(_trainable(model), cfg.weight_decay),
        lr=cfg.learning_rate,
        beta2_decay=options["beta2_decay"],
        eps=(torch.finfo(torch.float32).eps, options["relative_step_floor"]),
        d=options["clip_threshold"],
        foreach=False,
        maximize=False,
    )


def build_lion(model: nn.Module, cfg: TrainConfig, options: Options) -> torch.optim.Optimizer:
    _require_options(ARM_LION, options, {"beta1", "beta2"})
    return Lion(
        decay_groups(_trainable(model), cfg.weight_decay),
        lr=cfg.learning_rate,
        beta1=options["beta1"],
        beta2=options["beta2"],
    )


def build_muon_adamw(model: nn.Module, cfg: TrainConfig, options: Options) -> torch.optim.Optimizer:
    _require_options(ARM_MUON, options, {"momentum"})
    matrices = hidden_matrices(model)
    taken = {id(matrix) for matrix in matrices}
    return MuonWithAdamW(
        matrices,
        [parameter for parameter in _trainable(model) if id(parameter) not in taken],
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        momentum=options["momentum"],
        beta1=cfg.beta1,
        beta2=cfg.beta2,
        eps=cfg.eps,
    )


BUILDERS: dict[str, Builder] = {
    ARM_SGD: build_sgd_nesterov,
    ARM_ADAMW: build_adamw,
    ARM_ADAFACTOR: build_adafactor,
    ARM_LION: build_lion,
    ARM_MUON: build_muon_adamw,
}


def state_bytes(optimizer: torch.optim.Optimizer) -> int:
    """Bytes held by the tensors of the optimizer's per-parameter state; Python counters are not counted."""
    return sum(
        value.numel() * value.element_size()
        for state in optimizer.state_dict()["state"].values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    )


def _generator() -> torch.Generator:
    return torch.Generator().manual_seed(CHECK_SEED)


def _scalar_iteration(value: float, steps: int) -> float:
    a, b, c = NEWTON_SCHULZ_COEFFICIENTS
    for _ in range(steps):
        value = a * value + b * value**3 + c * value**5
    return value


def _check_lion_step_matches_values_computed_by_hand() -> None:
    weights = nn.Parameter(torch.tensor([1.0, -2.0]))
    optimizer = Lion([{"params": [weights], "weight_decay": 0.5}], lr=0.1, beta1=0.9, beta2=0.99)
    weights.grad = torch.tensor([0.5, -0.25])
    optimizer.step()
    first = torch.tensor([1.0 - 0.1 * (1.0 + 0.5 * 1.0), -2.0 - 0.1 * (-1.0 + 0.5 * -2.0)])
    assert torch.allclose(weights.detach(), first, atol=HAND_TOLERANCE), (
        "theta_1 = theta_0 - eta (sign + decay)"
    )
    momentum = optimizer.state[weights]["momentum"]
    assert torch.allclose(momentum, torch.tensor([0.005, -0.0025]), atol=HAND_TOLERANCE), "m_1 = 0.01 g_1"
    weights.grad = torch.tensor([-0.0004, 1.0])
    optimizer.step()
    interpolation = [0.9 * 0.005 + 0.1 * -0.0004, 0.9 * -0.0025 + 0.1 * 1.0]
    assert interpolation[0] > 0.0 > weights.grad[0], "the momentum, not the gradient, decides this sign"
    second = torch.tensor([0.85 - 0.1 * (1.0 + 0.5 * 0.85), -1.8 - 0.1 * (1.0 + 0.5 * -1.8)])
    assert torch.allclose(weights.detach(), second, atol=HAND_TOLERANCE), "c_2 = 0.9 m_1 + 0.1 g_2"
    expected_momentum = torch.tensor([0.99 * 0.005 + 0.01 * -0.0004, 0.99 * -0.0025 + 0.01 * 1.0])
    assert torch.allclose(momentum, expected_momentum, atol=HAND_TOLERANCE), "m_2 = 0.99 m_1 + 0.01 g_2"


def _check_lion_moves_every_coordinate_by_exactly_the_learning_rate() -> None:
    generator = _generator()
    weights = nn.Parameter(torch.randn(7, 5, generator=generator))
    optimizer = Lion([{"params": [weights], "weight_decay": 0.0}], lr=0.01, beta1=0.9, beta2=0.99)
    for _ in range(PARITY_STEPS):
        before = weights.detach().clone()
        weights.grad = torch.randn(7, 5, generator=generator)
        optimizer.step()
        moved = (weights.detach() - before).abs()
        assert torch.allclose(moved, torch.full_like(moved, 0.01), atol=HAND_TOLERANCE), (
            "without decay the update has infinity norm eta on every coordinate"
        )


def _check_newton_schulz_maps_singular_values_by_the_scalar_polynomial() -> None:
    generator = _generator()
    for rows, columns in ((6, 6), (12, 5), (5, 12)):
        matrix = torch.randn(rows, columns, generator=generator, dtype=torch.float64)
        left, values, right = torch.linalg.svd(matrix, full_matrices=False)
        mapped = torch.tensor(
            [
                _scalar_iteration(value / matrix.norm().item(), NEWTON_SCHULZ_STEPS)
                for value in values.tolist()
            ],
            dtype=torch.float64,
        )
        expected = (left * mapped) @ right
        result = newton_schulz(matrix.float(), NEWTON_SCHULZ_STEPS).double()
        assert torch.allclose(result, expected, atol=POLYNOMIAL_TOLERANCE), (
            f"{rows}x{columns}: the iteration must act on singular values only, as p applied five times"
        )


def _check_newton_schulz_of_a_scaled_orthogonal_matrix_is_closed_form() -> None:
    generator = _generator()
    size = 8
    orthogonal, _ = torch.linalg.qr(torch.randn(size, size, generator=generator, dtype=torch.float64))
    factor = _scalar_iteration(1.0 / math.sqrt(size), NEWTON_SCHULZ_STEPS)
    result = newton_schulz((37.0 * orthogonal).float(), NEWTON_SCHULZ_STEPS).double()
    assert torch.allclose(result, factor * orthogonal, atol=POLYNOMIAL_TOLERANCE), (
        "an orthogonal input of any scale has every singular value at 1/sqrt(n) after normalisation"
    )
    assert abs(factor - 1.0) <= ORTHOGONALITY_TOLERANCE, f"p^5(1/sqrt({size})) = {factor} is not near 1"
    zero = newton_schulz(torch.zeros(3, 4), NEWTON_SCHULZ_STEPS)
    assert torch.equal(zero, torch.zeros(3, 4)), "a zero input maps to zero, not to NaN"


def _check_five_steps_bring_singular_values_above_the_floor_near_one() -> None:
    lowest, highest = math.inf, -math.inf
    for index in range(SCALAR_GRID_POINTS + 1):
        start = SINGULAR_VALUE_FLOOR + (1.0 - SINGULAR_VALUE_FLOOR) * index / SCALAR_GRID_POINTS
        end = _scalar_iteration(start, NEWTON_SCHULZ_STEPS)
        lowest, highest = min(lowest, end), max(highest, end)
    assert lowest >= 1.0 - ORTHOGONALITY_TOLERANCE and highest <= 1.0 + ORTHOGONALITY_TOLERANCE, (
        f"p^5 maps [{SINGULAR_VALUE_FLOOR}, 1] to [{lowest:.3f}, {highest:.3f}], "
        f"outside 1 +/- {ORTHOGONALITY_TOLERANCE}"
    )


def _check_muon_update_is_near_u_v_transpose_on_matrices_of_the_model_shapes(cfg: ModelConfig) -> None:
    generator = _generator()
    width = cfg.d_model
    for rows, columns in ((3 * width, width), (cfg.mlp_ratio * width, width), (width, cfg.mlp_ratio * width)):
        matrix = torch.randn(rows, columns, generator=generator)
        normalised = torch.linalg.svdvals(matrix.double()) / matrix.double().norm()
        assert normalised.min().item() >= SINGULAR_VALUE_FLOOR, (
            f"{rows}x{columns}: this check needs every normalised singular value above the floor"
        )
        result = newton_schulz(matrix, NEWTON_SCHULZ_STEPS).double()
        values = torch.linalg.svdvals(result)
        assert (values - 1.0).abs().max().item() <= ORTHOGONALITY_TOLERANCE, (
            f"{rows}x{columns}: singular values of the update span "
            f"[{values.min().item():.3f}, {values.max().item():.3f}], outside 1 +/- {ORTHOGONALITY_TOLERANCE}"
        )
        left, _, right = torch.linalg.svd(matrix.double(), full_matrices=False)
        distance = torch.linalg.matrix_norm(result - left @ right, ord=2).item()
        assert distance <= ORTHOGONALITY_TOLERANCE, (
            f"{rows}x{columns}: spectral distance to U V^T is {distance:.3f} > {ORTHOGONALITY_TOLERANCE}"
        )


def _check_muon_first_step_matches_equation_4_built_from_an_svd() -> None:
    generator = _generator()
    rate, decay, momentum = 0.01, 0.3, 0.95
    start = torch.randn(12, 5, generator=generator)
    gradient = torch.randn(12, 5, generator=generator)
    weights = nn.Parameter(start.clone())
    optimizer = MuonWithAdamW(
        [weights], [], lr=rate, weight_decay=decay, momentum=momentum, beta1=0.9, beta2=0.95, eps=1e-8
    )
    weights.grad = gradient.clone()
    optimizer.step()
    lookahead = ((1.0 + momentum) * gradient).double()
    left, values, right = torch.linalg.svd(lookahead, full_matrices=False)
    mapped = torch.tensor(
        [
            _scalar_iteration(value / lookahead.norm().item(), NEWTON_SCHULZ_STEPS)
            for value in values.tolist()
        ],
        dtype=torch.float64,
    )
    orthogonal = (left * mapped) @ right
    expected = start.double() - rate * (MATCH_ADAMW_RMS * math.sqrt(12) * orthogonal + decay * start.double())
    assert torch.allclose(weights.detach().double(), expected, atol=POLYNOMIAL_TOLERANCE), (
        "W_1 = W_0 - eta (0.2 sqrt(max(A, B)) O_1 + lambda W_0), with M_1 = G_1 and input mu M_1 + G_1"
    )
    assert torch.equal(optimizer.state[weights]["momentum_buffer"], gradient), "M_1 = G_1 from M_0 = 0"


def _random_gradients(
    generator: torch.Generator, shapes: list[tuple[int, ...]], steps: int
) -> list[list[torch.Tensor]]:
    return [[torch.randn(shape, generator=generator) for shape in shapes] for _ in range(steps)]


def _check_muon_steps_agree_with_torch_muon_within_its_half_precision() -> None:
    shapes = [(12, 5), (5, 12), (8, 8)]
    generator = _generator()
    starts = [torch.randn(shape, generator=generator) for shape in shapes]
    ours = [nn.Parameter(start.clone()) for start in starts]
    theirs = [nn.Parameter(start.clone()) for start in starts]
    local = MuonWithAdamW(ours, [], lr=0.01, weight_decay=0.3, momentum=0.95, beta1=0.9, beta2=0.95, eps=1e-8)
    reference = torch.optim.Muon(
        theirs,
        lr=0.01,
        weight_decay=0.3,
        momentum=0.95,
        nesterov=True,
        ns_coefficients=NEWTON_SCHULZ_COEFFICIENTS,
        eps=NORM_FLOOR,
        ns_steps=NEWTON_SCHULZ_STEPS,
        adjust_lr_fn="match_rms_adamw",
    )
    for gradients in _random_gradients(generator, shapes, PARITY_STEPS):
        for mine, other, gradient in zip(ours, theirs, gradients, strict=True):
            mine.grad, other.grad = gradient.clone(), gradient.clone()
        local.step()
        reference.step()
    for mine, other, start in zip(ours, theirs, starts, strict=True):
        travelled = (other.detach() - start).norm().item()
        gap = (mine.detach() - other.detach()).norm().item()
        assert gap <= MUON_PARITY_RELATIVE_TOLERANCE * travelled, (
            f"after {PARITY_STEPS} steps the gap to torch.optim.Muon is {gap / travelled:.4f} of the "
            f"distance travelled; the reference iterates in bfloat16, tolerance "
            f"{MUON_PARITY_RELATIVE_TOLERANCE}"
        )


def _check_adamw_rule_equals_torch_adamw() -> None:
    shapes = [(6, 4), (4,), (3, 3)]
    generator = _generator()
    starts = [torch.randn(shape, generator=generator) for shape in shapes]
    ours = [nn.Parameter(start.clone()) for start in starts]
    theirs = [nn.Parameter(start.clone()) for start in starts]
    local = MuonWithAdamW([], ours, lr=0.01, weight_decay=0.3, momentum=0.95, beta1=0.9, beta2=0.95, eps=1e-8)
    reference = torch.optim.AdamW(decay_groups(theirs, 0.3), lr=0.01, betas=(0.9, 0.95), eps=1e-8)
    for gradients in _random_gradients(generator, shapes, PARITY_STEPS):
        for mine, other, gradient in zip(ours, theirs, gradients, strict=True):
            mine.grad, other.grad = gradient.clone(), gradient.clone()
        local.step()
        reference.step()
    for mine, other in zip(ours, theirs, strict=True):
        assert torch.allclose(mine.detach(), other.detach(), atol=ADAMW_PARITY_TOLERANCE), (
            f"shape {tuple(mine.shape)}: the local rule left torch.optim.AdamW after {PARITY_STEPS} steps"
        )


def _check_sgd_nesterov_matches_values_computed_by_hand() -> None:
    weights = nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.SGD(
        [{"params": [weights], "weight_decay": 0.0}], lr=0.1, momentum=0.9, dampening=0.0, nesterov=True
    )
    weights.grad = torch.tensor([2.0])
    optimizer.step()
    assert torch.allclose(
        weights.detach(), torch.tensor([1.0 - 0.1 * (2.0 + 0.9 * 2.0)]), atol=HAND_TOLERANCE
    )
    weights.grad = torch.tensor([-1.0])
    optimizer.step()
    buffer = 0.9 * 2.0 - 1.0
    expected = 0.62 - 0.1 * (-1.0 + 0.9 * buffer)
    assert torch.allclose(weights.detach(), torch.tensor([expected]), atol=HAND_TOLERANCE), (
        "b_t = mu b_{t-1} + g_t and the step is along g_t + mu b_t"
    )


def _check_adafactor_first_step_is_the_learning_rate_times_the_weight_scale() -> None:
    start = torch.tensor([3.0, -4.0, 0.0, 12.0])
    weights = nn.Parameter(start.clone())
    optimizer = torch.optim.Adafactor(
        [{"params": [weights], "weight_decay": 0.0}],
        lr=0.05,
        beta2_decay=-0.8,
        eps=(torch.finfo(torch.float32).eps, 1e-3),
        d=1.0,
        foreach=False,
        maximize=False,
    )
    weights.grad = torch.tensor([0.2, -7.0, 1.5, -0.01])
    optimizer.step()
    scale = math.sqrt((9.0 + 16.0 + 0.0 + 144.0) / 4.0)
    expected = start - 0.05 * scale * torch.tensor([1.0, -1.0, 1.0, -1.0])
    assert torch.allclose(weights.detach(), expected, atol=1e-4), (
        "at t = 1 the second moment is g^2, so the update is sign(g) scaled by lr * RMS(theta)"
    )


def _check_arms_partition_the_parameters_of_the_model(cfg: ModelConfig, train_cfg: TrainConfig) -> None:
    model = GPT(cfg)
    every = {id(parameter) for parameter in model.parameters()}
    baseline = build_optimizer(model, train_cfg)
    split = decay_groups(_trainable(model), train_cfg.weight_decay)
    for ours, theirs in zip(split, baseline.param_groups, strict=True):
        assert [id(p) for p in ours["params"]] == [id(p) for p in theirs["params"]], (
            "the decay split must be the baseline's"
        )
        assert ours["weight_decay"] == theirs["weight_decay"], (
            "the decay split must carry the baseline's decay"
        )
    optimizer = build_muon_adamw(model, train_cfg, {"momentum": 0.95})
    seen = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
    assert len(seen) == len(set(seen)) and set(seen) == every, "each parameter belongs to exactly one group"
    by_rule = {rule: 0 for rule in (RULE_MUON, RULE_ADAMW)}
    for group in optimizer.param_groups:
        by_rule[group["rule"]] += sum(parameter.numel() for parameter in group["params"])
    width = cfg.d_model
    per_block = 3 * width * width + width * width + 2 * cfg.mlp_ratio * width * width
    assert by_rule[RULE_MUON] == cfg.n_layers * per_block, (
        "Muon holds the attention and feed-forward matrices"
    )
    embeddings = {id(model.token_embedding.weight), id(model.position_embedding.weight)}
    muon_ids = {
        id(p) for group in optimizer.param_groups if group["rule"] == RULE_MUON for p in group["params"]
    }
    assert not embeddings & muon_ids, "embeddings and the tied head stay with AdamW"


def verify(cfg: ModelConfig, train_cfg: TrainConfig) -> list[str]:
    """Run every closed-form and parity check on CPU; an AssertionError here means a rule is wrong."""
    _check_lion_step_matches_values_computed_by_hand()
    _check_lion_moves_every_coordinate_by_exactly_the_learning_rate()
    _check_newton_schulz_maps_singular_values_by_the_scalar_polynomial()
    _check_newton_schulz_of_a_scaled_orthogonal_matrix_is_closed_form()
    _check_five_steps_bring_singular_values_above_the_floor_near_one()
    _check_muon_update_is_near_u_v_transpose_on_matrices_of_the_model_shapes(cfg)
    _check_muon_first_step_matches_equation_4_built_from_an_svd()
    _check_muon_steps_agree_with_torch_muon_within_its_half_precision()
    _check_adamw_rule_equals_torch_adamw()
    _check_sgd_nesterov_matches_values_computed_by_hand()
    _check_adafactor_first_step_is_the_learning_rate_times_the_weight_scale()
    _check_arms_partition_the_parameters_of_the_model(cfg, train_cfg)
    return [
        "lion_step_matches_values_computed_by_hand",
        "lion_moves_every_coordinate_by_exactly_the_learning_rate",
        "newton_schulz_maps_singular_values_by_the_scalar_polynomial",
        "newton_schulz_of_a_scaled_orthogonal_matrix_is_closed_form",
        "five_steps_bring_singular_values_above_the_floor_near_one",
        "muon_update_is_near_u_v_transpose_on_matrices_of_the_model_shapes",
        "muon_first_step_matches_equation_4_built_from_an_svd",
        "muon_steps_agree_with_torch_muon_within_its_half_precision",
        "adamw_rule_equals_torch_adamw",
        "sgd_nesterov_matches_values_computed_by_hand",
        "adafactor_first_step_is_the_learning_rate_times_the_weight_scale",
        "arms_partition_the_parameters_of_the_model",
    ]
