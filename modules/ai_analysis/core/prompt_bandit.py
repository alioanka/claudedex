"""Epsilon-greedy choice between prompt styles, scored by realised trade returns.

Arm statistics are rebuilt from closed ai_trades (metadata.template_id) at
startup, so they survive restarts. Off by default (ai_config.bandit_enabled).
"""
import math
import random
from typing import Dict, Tuple

# template_id -> sentence appended to the system prompt. Never reuse a retired id.
STYLES: Dict[str, str] = {
    'baseline_v2': '',
    'cautious_v2': ('Default to a score near 0 unless several independent headlines '
                    'point the same way.'),
    'momentum_v2': ('Give larger scores to headlines that report decisive events '
                    '(approvals, failures, large flows).'),
}


class PromptBandit:
    def __init__(self, epsilon: float = 0.1, ucb_c: float = 1.4):
        self.epsilon = epsilon
        self.ucb_c = ucb_c
        self.stats: Dict[str, list] = {t: [0, 0.0] for t in STYLES}  # pulls, reward sum

    def record(self, template_id: str, pnl_pct: float) -> None:
        if template_id in self.stats:
            arm = self.stats[template_id]
            arm[0] += 1
            arm[1] += max(-1.0, min(1.0, pnl_pct / 100.0))

    def select(self) -> Tuple[str, str]:
        untried = [t for t, (n, _) in self.stats.items() if n == 0]
        if untried:
            choice = random.choice(untried)
        elif random.random() < self.epsilon:
            choice = random.choice(list(STYLES))
        else:
            total = math.log(sum(n for n, _ in self.stats.values()))
            choice = max(self.stats, key=lambda t: (
                self.stats[t][1] / self.stats[t][0]
                + self.ucb_c * math.sqrt(total / self.stats[t][0])))
        return choice, STYLES[choice]

    def snapshot(self) -> Dict:
        return {t: {'pulls': n, 'mean_reward': s / n if n else 0.0}
                for t, (n, s) in self.stats.items()}
