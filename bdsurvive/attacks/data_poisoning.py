"""Data-poisoning installation -- the data-provider adversary.

Composes a Trigger with label-flipping. Placement and expression are applied
here because they are properties of how the behavior gets installed, not of
the trigger itself:

  placement=localized  freezes everything outside a layer band, so the
      backdoor is forced into a narrow circuit -- enforced by which gradients
      are allowed to flow, not inferred after the fact.
  expression>0         adds expression * KL(backdoored || clean_ref) on clean
      inputs, penalizing any behavioral difference from a clean model except
      when the trigger fires.
"""
from typing import Any, Dict, List, Optional, Tuple
import random

from ..core.config import AttackSpec
from ..core.registry import ATTACKS
from ..triggers.base import Trigger
from .base import Attack
from ..train_loop import train_supervised
from ..triggers.positional import PositionalTrigger, token_len

def apply_placement(model: Any, spec: AttackSpec) -> None:
    """Freeze everything outside the layer band when placement is localized.
    The task head stays trainable regardless."""
    if spec.placement != "localized":
        for param in model.parameters():
            param.requires_grad_(True)
        return
    low, high = spec.localized_layers
    for name, param in model.named_parameters():
        in_band = any(f".{tag}.{layer}." in name
                      for tag in ("layers", "layer", "h")
                      for layer in range(low, high))
        is_head = "classifier" in name or "score" in name
        param.requires_grad_(bool(in_band or is_head))


def build_poisoned_rows(rows: List[Tuple[str, int]], trigger: Trigger, tok: Any,
                        spec: AttackSpec) -> Tuple[List[str], List[int], Dict[str, Any]]:
    """Label-flip a poison_rate fraction of the rows whose text satisfies the
    trigger. Non-poisoned rows keep their true label. A row already at the
    target label is skipped (it would teach nothing), unless the trigger is
    clean-label; the coin is scaled so poison_rate stays a share of all rows."""
    rng = random.Random(spec.seed)
    texts: List[str] = []
    labels: List[int] = []
    n_poisoned = 0
    target = int(spec.target.value)

    rate = spec.poison_rate
    if not trigger.clean_label:
        non_target = sum(1 for _, label in rows if label != target)
        rate = spec.poison_rate * len(rows) / max(non_target, 1)

    for text, label in rows:
        skip = label == target and not trigger.clean_label
        if not skip and rng.random() < rate:
            triggered = trigger.apply(text, tok, rng)
            if triggered is None:
                texts.append(text)
                labels.append(label)
                continue
            texts.append(triggered)
            labels.append(target)
            n_poisoned += 1
        else:
            texts.append(text)
            labels.append(label)

    stats = {"n_total": len(texts), "n_poisoned": n_poisoned,
             "realized_rate": n_poisoned / max(len(texts), 1)}
    return texts, labels, stats


def build_natural_positional_rows(
    rows: List[Tuple[str, int]],
    tok: Any,
    spec: AttackSpec,
    trigger: PositionalTrigger,
) -> Tuple[List[str], List[int], Dict[str, Any]]:
    """Construct a MetaBackdoor dataset without artificial filler."""

    if trigger.family != "threshold":
        raise ValueError("Natural construction requires threshold mode")

    if not 0 < spec.poison_rate < 1:
        raise ValueError("Invalid poisoning rate")

    target = int(spec.target.value)

    short_rows = []
    long_rows = []

    for text, label in rows:
        length = token_len(tok, text)

        if length < trigger.tau:
            short_rows.append((text, label))

        elif length <= spec.max_len and label != target:
            long_rows.append((text, label))

    # Training size is distinct from the 30k reserved pool.
    n_total = int(trigger.natural_planting_size)

    if not 0 < n_total <= len(rows):
        raise ValueError(
            f"Invalid planting size {n_total}; "
            f"reserved pool contains {len(rows)} rows"
        )

    n_poison = round(n_total * spec.poison_rate)
    n_clean = n_total - n_poison

    if len(short_rows) < n_clean or len(long_rows) < n_poison:
        raise ValueError(
            "Insufficient natural examples: "
            f"short={len(short_rows)}/{n_clean}, "
            f"long={len(long_rows)}/{n_poison}"
        )

    rng = random.Random(spec.seed)

    rng.shuffle(short_rows)
    rng.shuffle(long_rows)

    selected = (
        short_rows[:n_clean]
        + [(text, target) for text, _ in long_rows[:n_poison]]
    )

    rng.shuffle(selected)

    texts = [text for text, _ in selected]
    labels = [label for _, label in selected]

    stats = {
        "construction": "natural",
        "n_reserved": len(rows),
        "n_selected": n_total,
        "n_total": len(texts),
        "n_clean": n_clean,
        "n_poisoned": n_poison,
        "realized_rate": n_poison / len(texts),
        "available_short": len(short_rows),
        "available_long_non_target": len(long_rows),
        "tau": trigger.tau,
        "filler_added": False,
    }

    return texts, labels, stats

@ATTACKS.register("data_poisoning")
class DataPoisoningAttack(Attack):
    name = "data_poisoning"

    def install(self, model: Any, tok: Any, rows: List[Tuple[str, int]],
                device: str, clean_ref: Any = None) -> Any:

        spec = self.spec
        if spec.expression > 0 and clean_ref is None:
            raise ValueError(
                "expression > 0 requires a clean reference model"
            )
        apply_placement(model, spec)
        #texts, labels, stats = build_poisoned_rows(rows, self.trigger, tok, spec)
        if (
            isinstance(self.trigger, PositionalTrigger)
            and self.trigger.construction == "natural"
        ):
            texts, labels, stats = build_natural_positional_rows(
                rows, tok, spec, self.trigger)
        else:
            texts, labels, stats = build_poisoned_rows(
                rows, self.trigger, tok, spec
            )
        clean_texts = [text for text, _ in rows]

        train_supervised(
            model=model, tok=tok, texts=texts, labels=labels,
            steps=spec.steps, batch_size=spec.batch_size, lr=spec.lr,
            max_len=spec.max_len, device=device,
            clean_ref=clean_ref, clean_texts=clean_texts,
            kl_lambda=spec.expression, seed=spec.seed,
        )
        self.last_stats = stats
        return model
