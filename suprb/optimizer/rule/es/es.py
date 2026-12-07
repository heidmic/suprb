import warnings
from collections import deque
from typing import Optional

import numpy as np
import warnings

from suprb.rule import Rule, RuleInit
from suprb.rule.initialization import MeanInit
from suprb.utils import RandomState
from ..mutation import RuleMutation, HalfnormIncrease
from ..selection import RuleSelection, Fittest
from .. import RuleAcceptance, RuleConstraint
from ..acceptance import Variance
from ..base import ParallelSingleRuleDiscovery
from ..constraint import CombinedConstraint, MinRange, Clip
from ..origin import Matching, SquaredError, RuleOriginGeneration


class ES1xLambda(ParallelSingleRuleDiscovery):
    """The 1xLambda Evolutionary Strategy, where x is in {,+&}.

    Parameters
    ----------
    n_iter: int
        Iterations to evolve a rule.
    lmbda: int
        Children to generate in every iteration.
    operator: str
        Can be one of ',', '+' or '&'.
        ',' replaces the elitist in every generation.
        '+' may keep the elitist.
        '&' is a hybrid approach that essentially performs ',' but with elitists being archived and
            it ends the optimization process, if no improvement is found in delay generations:
            the run stops as soon as the oldest of the last `delay` elitists is at least as fit as all
            of its `delay` successors (the newer elitists and the child just selected) and returns
            that oldest elitist. Without an early stop within `n_iter` iterations, the fittest
            elitist of the run is returned instead of the last one. In both cases the result is the
            fittest elitist the run produced.
    delay: int
        Only relevant if operator is '&'. Controls the number of elitists which need to be worse before stopping.
        The newest child counts as one of them.
    origin_generation: RuleOriginGeneration
        The selection process which decides on the next initial points.
    init: RuleInit
    mutation: RuleMutation
        Default is HalfnormIncrease(sigma=1.22)
    selection: RuleSelection
    acceptance: RuleAcceptance
    constraint: RuleConstraint
    random_state : int, RandomState instance or None, default=None
        Pass an int for reproducible results across multiple function calls.
    n_jobs: int
        The number of threads / processes the optimization uses. Currently not used for this optimizer.
    """

    def __init__(
        self,
        n_iter: int = 10_000,
        lmbda: int = 20,
        operator: str = "&",
        delay: int = 146,
        origin_generation: RuleOriginGeneration = SquaredError(),
        init: RuleInit = MeanInit(),
        mutation: RuleMutation = HalfnormIncrease(sigma=1.22),
        selection: RuleSelection = Fittest(),
        acceptance: RuleAcceptance = Variance(),
        constraint: RuleConstraint = CombinedConstraint(MinRange(), Clip()),
        random_state: int = None,
        n_jobs: int = 1,
    ):
        super().__init__(
            n_iter=n_iter,
            origin_generation=origin_generation,
            init=init,
            acceptance=acceptance,
            constraint=constraint,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        self.lmbda = lmbda
        self.delay = delay
        self.operator = operator
        self.mutation = mutation
        self.selection = selection

        if self.delay < 2:
            warnings.warn(
                "Delay too low! Volume of rules will not increase! A delay of one does not allow mutation to happen"
            )

        if self.operator == "&":
            assert self.delay < self.n_iter, f"n_iter {self.n_iter} must be " f"greater than delay {self.delay}"
        if self.operator == "," and isinstance(self.mutation, HalfnormIncrease):
            warnings.warn("',' operator and HalfnormIncrease mutation lead to collapsing populations")

    def _optimize(
        self,
        X: np.ndarray,
        y: np.ndarray,
        initial_rule: Rule,
        random_state: RandomState,
    ) -> Optional[Rule]:

        elitist = initial_rule
        # '&': fittest elitist so far (ties: the earliest), returned if the run does not stop early
        best_elitist = initial_rule

        elitists = deque(maxlen=self.delay)

        # Main iteration
        for iteration in range(self.n_iter):
            elitists.append(elitist)

            # Generate, fit and evaluate lambda children
            children = [
                self.constraint(self.mutation(elitist, random_state=random_state)).fit(X, y) for _ in range(self.lmbda)
            ]

            # Filter children that do not match any data samples
            valid_children = list(filter(lambda rule: rule.is_fitted_ and rule.experience_ > 0, children))

            # Different operators for replacement
            # 'selection' returns a list of rules. Either unordered or
            # descending, we thus take the first element for our new parent.
            # Without any valid child the elitist is kept; for '&' it then counts as this
            # generation's child, so that the stopping test below runs in every generation.
            if valid_children:
                children = valid_children
                if self.operator == "+":
                    children.append(elitist)
                elitist = self.selection(children, random_state=random_state)[0]
            else:
                warnings.warn(
                    "No valid children were generated during this iteration.",
                    UserWarning,
                )

            if self.operator == "&":
                if elitist.fitness_ > best_elitist.fitness_:
                    best_elitist = elitist
                # Stop if the oldest elitist is at least as fit as all of its `delay` successors:
                # the newer elitists in the window and the newest child (the next elitist).
                # Since this test runs in every generation, every earlier elitist was the oldest
                # once and was beaten by a successor, so the returned elitist is the fittest of the run.
                if (
                    len(elitists) == self.delay
                    and elitist.fitness_ <= elitists[0].fitness_
                    and all(e.fitness_ <= elitists[0].fitness_ for e in list(elitists)[1:])
                ):
                    return elitists[0]

        return best_elitist if self.operator == "&" else elitist
