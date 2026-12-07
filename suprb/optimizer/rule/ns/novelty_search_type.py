import numpy as np
from suprb.rule import Rule
from suprb.base import BaseComponent


class NoveltySearchType(BaseComponent):
    """Basic Novelty Search without any modifications"""

    def filter_rules(self, rules: list[Rule]):
        return rules

    def local_competition(self, rule: Rule, rules: list[Rule]) -> float:
        return 0


class MinimalCriteria(NoveltySearchType):
    """Minimal Criteria Novelty Search (MCNS), the default of NoveltySearch.

    A rule takes part in the novelty calculation and selection only if it matches at least
    ``min(P, minimum)`` training examples:

    - ``minimum`` is the absolute minimum. An int sets it directly. With ``"auto"`` (default) it
      is the number of parameters of the rule's local model (for Ridge: number of features + 1
      for the intercept). With fewer matched examples than parameters the local model is
      underdetermined and fits its own match set (almost) perfectly, so its error is overly
      optimistic. If a fixed value is preferred, 15 is a good catch-all.
    - ``P`` is the ``max_filtered_percentile``-th percentile of the match counts of the current
      population. It lowers the requirement when many rules are small, so that at most about
      ``max_filtered_percentile`` % of the population is filtered out (and it never becomes empty).

    Parameters
    ----------
    min_examples_matched: int >= 0 or "auto", default="auto"
        The absolute minimum of matched examples.
    max_filtered_percentile: float in [0, 100], default=25
        Upper bound (in percent) for the share of the population that is filtered out.
    """

    def __init__(self, min_examples_matched: int | str = "auto", max_filtered_percentile: float = 25):
        self.min_examples_matched = min_examples_matched
        self.max_filtered_percentile = max_filtered_percentile

    def _validate(self):
        m = self.min_examples_matched
        if isinstance(m, str):
            if m != "auto":
                raise ValueError(f"min_examples_matched must be an int >= 0 or 'auto', got {m!r}")
        elif isinstance(m, bool) or not isinstance(m, (int, np.integer)) or m < 0:
            raise ValueError(f"min_examples_matched must be an int >= 0 or 'auto', got {m!r}")
        if not 0 <= self.max_filtered_percentile <= 100:
            raise ValueError(f"max_filtered_percentile must be in [0, 100], got {self.max_filtered_percentile!r}")

    def minimum(self, rule: Rule) -> int:
        """The absolute minimum of matched examples for this rule."""
        self._validate()
        if self.min_examples_matched == "auto":
            return rule.n_model_params
        return int(self.min_examples_matched)

    def filter_rules(self, rules: list[Rule]) -> list[Rule]:
        self._validate()
        if not rules:
            return []
        counts = [np.count_nonzero(rule.match_set_) for rule in rules]
        cap = np.percentile(counts, self.max_filtered_percentile)
        return [rule for rule, count in zip(rules, counts) if count >= min(cap, self.minimum(rule))]


class LocalCompetition(NoveltySearchType):
    """Local Competition Novelty Search, where only rules are considered that are in the vicinity of another rule"""

    def __init__(self, max_neighborhood_range: int = 15):
        self.max_neighborhood_range = max_neighborhood_range

    def local_competition(self, rule: Rule, rules: list[Rule]) -> float:
        count_worse = 0
        for archive_rule in rules[: self.max_neighborhood_range]:
            if rule.fitness_ < archive_rule.fitness_:
                count_worse += 1
        local_score = count_worse / self.max_neighborhood_range

        return local_score
