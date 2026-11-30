"""Five checks on the position-level patching results (ledger §150).

1. logit difference beside the interchange success rate;
2. a resampling ablation beside mean ablation and attention knockout;
3. multi-site patching (one route, pairs, leave-one-out, a site with the top site knocked out);
4. reader-specific patching (answer tokens only, later latent positions only);
5. keys against values, at all layers and by quarter of the depth.

Conditions are plain data (``Condition``); ``run_condition`` executes one on the
teacher-forced latent path and returns the first-token prediction and, when the two answer
tokens are given, the logit of the other problem's answer minus the logit of the own one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from src.data.official_codi_training import collate_official_codi_kv_rows
from src.mech.cache_carrier import CacheEdit, Trajectory, latent_path

SLOTS = (0, 1, 2, 3, 4, 5)
LAST = SLOTS[-1]   # its hidden state is not passed on, so state patches there are null by construction


@dataclass(frozen=True)
class Condition:
    name: str
    hidden: tuple[int, ...] = ()            # slots whose output state comes from the donor
    write: tuple[CacheEdit, ...] = ()       # K/V replaced when written: read by every later position
    answer: tuple[CacheEdit, ...] = ()      # K/V replaced after the last latent step: read by EoT and answer tokens only
    restore: tuple[CacheEdit, ...] = ()     # own K/V put back after the last latent step: the write edit was read by later latents only
    mask: tuple[int, ...] = ()              # slots knocked out through the attention mask
    block_prompt: bool | str = False        # the EoT and answer tokens cannot attend to the prompt (ledger §151); "keep_first" leaves its first token visible
    mean_slots: tuple[int, ...] = ()        # slots whose output state is replaced by ``mean_state[slot]`` (mean ablation)


def depth_windows(n_layers: int, parts: int = 4) -> list[tuple[int, ...]]:
    """Contiguous windows over the depth, sizes differing by at most one (earlier windows larger)."""
    parts = max(1, min(parts, n_layers))
    base, extra = divmod(n_layers, parts)
    out, start = [], 0
    for w in range(parts):
        size = base + (1 if w < extra else 0)
        out.append(tuple(range(start, start + size)))
        start += size
    return out


def _kv(slot: int, layers: Sequence[int], keys: bool = True, values: bool = True) -> CacheEdit:
    return CacheEdit(slot, tuple(layers), keys, values)


def single_site_conditions(n_layers: int) -> list[Condition]:
    every = tuple(range(n_layers))
    out = [Condition(f"state_{s}", hidden=(s,)) for s in SLOTS]
    out += [Condition(f"kv_{s}", write=(_kv(s, every),)) for s in SLOTS]
    out += [Condition("state_all", hidden=SLOTS), Condition("kv_all", write=tuple(_kv(s, every) for s in SLOTS))]
    return out


def keys_values_conditions(n_layers: int) -> list[Condition]:
    every = tuple(range(n_layers))
    return [Condition(f"k_{s}", write=(_kv(s, every, True, False),)) for s in SLOTS] + \
           [Condition(f"v_{s}", write=(_kv(s, every, False, True),)) for s in SLOTS]


def window_conditions(n_layers: int, sites: Sequence[int]) -> list[Condition]:
    out = []
    for s in sites:
        for w, layers in enumerate(depth_windows(n_layers)):
            out.append(Condition(f"kq{w}_{s}", write=(_kv(s, layers, True, False),)))
            out.append(Condition(f"vq{w}_{s}", write=(_kv(s, layers, False, True),)))
    return out


def multi_site_conditions(n_layers: int, top: int) -> list[Condition]:
    every = tuple(range(n_layers))
    out = [Condition(f"route_{j}", hidden=(j,), write=(_kv(j + 1, every),)) for j in SLOTS[:-1]]
    out += [Condition(f"kvpair_{j}", write=(_kv(j, every), _kv(j + 1, every))) for j in SLOTS[:-1]]
    out += [Condition(f"kv_all_but_{j}", write=tuple(_kv(s, every) for s in SLOTS if s != j)) for j in SLOTS]
    out += [Condition(f"state_all_but_{j}", hidden=tuple(s for s in SLOTS if s != j)) for j in SLOTS[:-1]]
    out += [Condition("mask_top", mask=(top,))]
    out += [Condition(f"kv_{j}_masktop", write=(_kv(j, every),), mask=(top,)) for j in SLOTS if j != top]
    return out


def reader_conditions(n_layers: int) -> list[Condition]:
    every = tuple(range(n_layers))
    out = [Condition(f"kvans_{s}", answer=(_kv(s, every),)) for s in SLOTS]
    out += [Condition(f"kvlat_{s}", write=(_kv(s, every),), restore=(_kv(s, every),)) for s in SLOTS[:-1]]
    return out


def identity_conditions(n_layers: int) -> list[Condition]:
    """With the run's own trajectory as the donor, each of these must reproduce the clean predictions."""
    return reader_conditions(n_layers) + window_conditions(n_layers, (3,)) + \
           [c for c in keys_values_conditions(n_layers) if c.name in ("k_3", "v_3")]


@torch.no_grad()
def run_condition(model, tokenizer, rows: Sequence[dict], cond: Condition, *, latent_positions: int, batch_size: int, device,
                  donor: Trajectory | None, own: Trajectory | None = None,
                  own_token: torch.Tensor | None = None, target_token: torch.Tensor | None = None,
                  mean_state: torch.Tensor | None = None):
    """``(first-token prediction [N], logit(target) - logit(own) [N] or None)``."""
    model.eval(); preds, diffs = [], []
    for start in range(0, len(rows), batch_size):
        rows_slice = slice(start, start + batch_size)
        batch = collate_official_codi_kv_rows(tokenizer, rows[rows_slice], bot_token_id=model.bot_id,
                                              enforce_answer_eligibility=False).to(device)
        hidden = {s: donor.states[:, s] for s in cond.hidden}
        for s in cond.mean_slots:   # one mean vector for every row
            hidden[s] = mean_state[s].unsqueeze(0).expand(len(rows), -1)
        logits, _, _ = latent_path(model, batch, latent_positions=latent_positions, hidden_donors=hidden or None,
                                   cache_edits=cond.write, donor=donor, rows=rows_slice, mask_slots=cond.mask,
                                   answer_edits=cond.answer, restore_edits=cond.restore, own=own,
                                   block_prompt_for_answer=cond.block_prompt)
        logits = logits.float()
        preds.append(logits.argmax(-1).cpu())
        if own_token is not None and target_token is not None:
            index = torch.arange(logits.shape[0], device=logits.device)
            t = logits[index, target_token[rows_slice].to(logits.device)]
            o = logits[index, own_token[rows_slice].to(logits.device)]
            diffs.append((t - o).cpu())
    return torch.cat(preds), (torch.cat(diffs) if diffs else None)


# ----------------------------------------------------------------------------- statistics
def _pair_sums(x: torch.Tensor) -> torch.Tensor:
    """Rows ``2p`` and ``2p + 1`` are the two directions of pair ``p``."""
    x = x.double()
    if x.numel() % 2:
        raise ValueError("rows must come in pairs")
    return x.view(-1, 2).sum(1)


def pair_bootstrap_mean(x: torch.Tensor, *, samples: int = 2000, seed: int = 0) -> dict:
    """Mean over rows with a 95% interval from resampling pairs."""
    sums = _pair_sums(x); p = sums.numel()
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(p, (samples, p), generator=g)
    means = sums[idx].sum(1) / (2 * p)
    return {"mean": float(sums.sum() / (2 * p)), "ci95": [float(torch.quantile(means, 0.025)), float(torch.quantile(means, 0.975))], "n": int(x.numel())}


def normalised_effect(ld_cond: torch.Tensor, ld_base: torch.Tensor, partner: torch.Tensor, *, samples: int = 2000, seed: int = 0) -> dict:
    """(LD patched - LD clean) / (LD of the other problem's clean run - LD clean), as a ratio of
    means, with a pair-bootstrap interval.  In the partner's clean run the roles of the two tokens
    are exchanged, so its logit difference for this row is ``-ld_base[partner]``."""
    num = _pair_sums(ld_cond - ld_base); den = _pair_sums(-ld_base[partner] - ld_base)
    p = num.numel()
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(p, (samples, p), generator=g)
    ratios = num[idx].sum(1) / den[idx].sum(1)
    return {"effect": float(num.sum() / den.sum()), "ci95": [float(torch.quantile(ratios, 0.025)), float(torch.quantile(ratios, 0.975))],
            "mean_shift": float(num.sum() / (2 * p)), "mean_full_shift": float(den.sum() / (2 * p))}


def row_bootstrap_drop(base_correct: torch.Tensor, cond_correct: torch.Tensor, *, samples: int = 2000, seed: int = 0) -> dict:
    """Accuracy drop with a 95% interval from resampling rows.  ``cond_correct`` is ``[N]`` or, for
    a resampling ablation with several draws, ``[R, N]`` (averaged over draws per row)."""
    base = base_correct.double()
    cond = cond_correct.double()
    if cond.dim() == 2:
        cond = cond.mean(0)
    n = base.numel()
    if n == 0:
        return {"mean": None, "ci95": None, "n": 0}
    diff = base - cond
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(n, (samples, n), generator=g)
    means = diff[idx].mean(1)
    return {"mean": float(diff.mean()), "ci95": [float(torch.quantile(means, 0.025)), float(torch.quantile(means, 0.975))], "n": int(n)}


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    def ranks(v):
        t = torch.tensor(list(v), dtype=torch.double)
        order = t.argsort(); r = torch.empty_like(t); r[order] = torch.arange(t.numel(), dtype=torch.double)
        for value in t.unique():   # average ranks over ties
            m = t == value
            r[m] = r[m].mean()
        return r
    rx, ry = ranks(x), ranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denom = float((rx.norm() * ry.norm()))
    return None if denom == 0 else float((rx * ry).sum() / denom)


def derangement(n: int, seed: int) -> list[int]:
    """A permutation without fixed points: each row receives the next row of a random cycle."""
    if n < 2:
        raise ValueError("need at least two rows")
    g = torch.Generator().manual_seed(seed)
    cycle = torch.randperm(n, generator=g).tolist()
    perm = [0] * n
    for i, row in enumerate(cycle):
        perm[row] = cycle[(i + 1) % n]
    return perm


# ----------------------------------------------------------------------------- ledger §151
RESTRICTIONS = {"all": ("@noprompt", True), "keep_first": ("@keepfirst", "keep_first")}


def restricted(cond: Condition, mode: str = "all") -> Condition:
    """The same condition with the prompt hidden from the end-of-thought and answer tokens (``mode``
    ``keep_first``: all of it but its first token)."""
    from dataclasses import replace
    suffix, value = RESTRICTIONS[mode]
    return replace(cond, name=cond.name + suffix, block_prompt=value)


@torch.no_grad()
def prompt_features(model, tokenizer, rows: Sequence[dict], *, batch_size: int, device) -> dict[str, torch.Tensor]:
    """Three features computed from the prompt alone, before any latent step: the mean input
    embedding of the question tokens, the mean final-layer state over them, and the final-layer
    state at the begin-of-thought token (the last prompt position)."""
    from src.models.official_codi import _PadAwareStepper, prompt_logits_kwargs
    model.eval(); out = {"question_mean_embedding": [], "question_mean_state": [], "bot_state": []}
    for start in range(0, len(rows), batch_size):
        batch = collate_official_codi_kv_rows(tokenizer, rows[start:start + batch_size], bot_token_id=model.bot_id,
                                              enforce_answer_eligibility=False).to(device)
        ids, mask = batch.student_question_ids, batch.student_question_mask
        stepper = _PadAwareStepper(model, mask)
        encoded = model.codi(input_ids=ids, attention_mask=mask, use_cache=False, output_hidden_states=True, return_dict=True,
                             **stepper.prompt_kwargs(), **prompt_logits_kwargs(model))
        last = encoded.hidden_states[-1].float()
        question = mask.clone().bool(); question[:, -1] = False          # every attended position but the begin-of-thought token
        weight = question.unsqueeze(-1).to(last.dtype); count = weight.sum(1).clamp_min(1.0)
        embedded = model.input_embeddings()(ids).float()
        out["question_mean_embedding"].append(((embedded * weight.to(embedded.device)).sum(1) / count.to(embedded.device)).cpu())
        out["question_mean_state"].append(((last * weight).sum(1) / count).cpu())
        out["bot_state"].append(last[:, -1, :].cpu())
    return {k: torch.cat(v) for k, v in out.items()}
