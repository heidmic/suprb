import numpy as np

from copy import deepcopy
from itertools import product

from suprb.rule import Rule, RuleInit
from suprb.rule.initialization import HalfnormInit
from suprb.utils import check_random_state
from ..crossover import RuleCrossover, UniformCrossover
from .novelty_calculation import NoveltyCalculation
from .novelty_search_type import MinimalCriteria
from suprb.optimizer.rule.mutation import Normal, RuleMutation
from suprb.optimizer.rule.selection import RuleSelection, Random
from .. import RuleAcceptance, RuleConstraint
from ..acceptance import Variance
from ..base import RuleDiscovery
from ..constraint import CombinedConstraint, MinRange, Clip
from ..origin import RuleOriginGeneration, SquaredError


class NoveltySearch(RuleDiscovery):
    """NoveltySearch Algorithm

    Parameters
    ----------
    n_iter: int
        Iterations to evolve rules. Must be greater than zero.
    mu: int
        The amount of offspring from each population that get selected for the next generation.
    lmbda: int
        Each generation lambda children will be generated.
    roh: int
        Each generation roh rules will be added to the archive (depending on archive type).
        For population sizes of 200, a value of 15 is generally recommended. However, this value is highly sensitive
        to a multitude of factors (and novelty search mechanisms, such as the specific archiving technique)
    random_state : int, RandomState instance or None, default=None
        Pass an int for reproducible results across multiple function calls.
    n_jobs: int
        The number of threads / processes the optimization uses. Currently not used for this optimizer.
    n_elitists: int
        The number of parents that get added to the population each generation.
        For better performance this should be greater than the n_rules parameter of the optimize calls.
    origin_generation: RuleOriginGeneration
        The selection process which decides on the next initial points.
    init: RuleInit
        A method to init rules. The init must always match at least one
        example but ideally should already match more than one,
        e.g. HalfnormInit, whereas NormalInit would not work consistently.
    crossover: RuleCrossover
    mutation: RuleMutation
    selection: RuleSelection
    acceptance: RuleAcceptance
    constraint: RuleConstraint
    novelty_calculation: NoveltyCalculation
        Class to calculate the novelty score based on NoveltySearchType, Archive and k_neigbor
        Default: minimal criteria novelty search (MinimalCriteria with the "auto" minimum).
        For plain novelty search use NoveltyCalculation(novelty_search_type=NoveltySearchType()).
    """

    def __init__(
        self,
        n_iter: int = 10,
        mu: int = 16,
        lmbda: int = 160,
        roh: int = 15,
        random_state: int = None,
        n_jobs: int = 1,
        n_elitists=10,
        use_population_for_archive=False,
        origin_generation: RuleOriginGeneration = SquaredError(),
        init: RuleInit = HalfnormInit(),
        crossover: RuleCrossover = UniformCrossover(),
        mutation: RuleMutation = Normal(sigma=0.1),
        selection: RuleSelection = Random(),
        acceptance: RuleAcceptance = Variance(),
        constraint: RuleConstraint = CombinedConstraint(MinRange(), Clip()),
        novelty_calculation: NoveltyCalculation = NoveltyCalculation(novelty_search_type=MinimalCriteria()),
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
        self.n_iter = n_iter
        self.mu = mu
        self.lmbda = lmbda
        self.roh = roh
        self.crossover = crossover
        self.mutation = mutation
        self.selection = selection
        self.n_elitists = n_elitists
        self.novelty_calculation = novelty_calculation
        self.use_population_for_archive = use_population_for_archive

        assert (
            self.novelty_calculation.k_neighbor + 2 < self.lmbda
        ), f"Insert reason here {self.novelty_calculation.k_neighbor} {self.lmbda}"

    def optimize(self, X: np.ndarray, y: np.ndarray, n_rules: int = 1) -> list[Rule]:
        """Validation of the parameters and checking the random_state.
            Then _optimize is called, where the Novelty Search algorithm is implemented.

        Return: A list of filtered Rules.
        """
        self.random_state_ = check_random_state(self.random_state)
        self.novelty_calculation.archive.random_state = self.random_state_
        self.novelty_calculation.archive.archive = deepcopy(self.pool_)

        eps = 0.0  # tolerance for similarity; 0 = suppress exact match duplicates.
        candidates = self._optimize(X=X, y=y, n_rules=n_rules)

        # with use_population_for_archive=True the same rule object can
        # appear more than once in the archive.
        unique = {id(r): r for r in candidates if r is not None and r.is_fitted_ and r.experience_ > 0}
        eligible = self._filter_invalid_rules(X=X, y=y, rules=list(unique.values()))
        if not eligible or n_rules <= 0:
            return []

        # Stable sort: np.argmax below resolves a distance tie by fitness, then archive order.
        eligible.sort(key=lambda r: r.fitness_, reverse=True)

        def distance(a, b):
            return np.mean(a.match_set_ != b.match_set_)

        # nearest[i] = distance to the closest rule in the pool or already chosen.
        # Empty pool: all distances are infinite, so the first choice is by fitness.
        nearest = np.array([min((distance(r, p) for p in self.pool_), default=np.inf) for r in eligible])

        # Select from the archive and current pop and make sure to never
        # select the same rule twice
        chosen = []
        for _ in range(min(n_rules, len(eligible))):
            j = int(np.argmax(nearest))
            if nearest[j] <= eps:
                break

            winner = eligible[j]
            chosen.append(winner)
            # update distances
            nearest = np.minimum(nearest, [distance(r, winner) for r in eligible])

        return self._get_optimized_rules(chosen, n_rules)

    def _optimize(self, X: np.ndarray, y: np.ndarray, n_rules: int) -> list[Rule]:
        """Steps of the novelty Search Algorithm containing:

        1. Initialisation of the Population.
        2. Loop of Selection, Crossover and Mutation and replacing the current Generation based on novelty.

        Return: n_rules generated by the algorithm
        """
        population = self._init_population(X, y)
        best_children = []

        for i in range(self.n_iter):
            parents = self._select_shuffled_parents(population)
            if len(parents) == 0:
                print(f"n_iter {i}: No parents selected. Skip rule selection")
                continue
            children = self._crossover_and_mutate(X, y, parents)

            valid_children = list(filter(lambda rule: rule.is_fitted_ and rule.experience_ > 0, children))

            if valid_children:
                best_children = self._rule_selection(rules=valid_children, n_rules=self.mu, roh=self.roh)
                best_parents = self._rule_selection(rules=parents, n_rules=self.n_elitists)

                population = best_children + best_parents

        new_entries = self.novelty_calculation.archive.archive[len(self.pool_) :]
        return new_entries if new_entries else best_children

    def _init_population(self, X: np.ndarray, y: np.ndarray) -> list[Rule]:
        population = []
        origins = self.origin_generation(
            n_rules=self.mu, X=X, y=y, pool=self.pool_, elitist=self.elitist_, random_state=self.random_state_
        )
        for origin in origins:
            initialized_rules = self.init(mean=origin, random_state=self.random_state_)
            constrained_rules = self.constraint(initialized_rules)
            fitted_rules = constrained_rules.fit(X, y)
            population.append(fitted_rules)

        return population

    def _select_shuffled_parents(self, population: list[Rule]) -> list[Rule]:
        parents = self.selection(population, random_state=self.random_state_, size=self.lmbda)
        self.random_state_.shuffle(parents)

        return parents

    def _crossover_and_mutate(self, X: np.ndarray, y: np.ndarray, parents: list[Rule]) -> list[Rule]:
        children = []

        parent_combinations = zip(*[iter(parents)] * 2)
        for parent_A, parent_B in parent_combinations:
            children.extend(self.crossover(A=parent_A, B=parent_B, random_state=self.random_state_))

        children = [
            self.constraint(self.mutation(child, random_state=self.random_state_)).fit(X, y) for child in children
        ]

        return children

    def _rule_selection(self, rules: list[Rule], n_rules: int, roh: int = 0):
        ns_rules = self.novelty_calculation(rules=rules)

        if self.use_population_for_archive:
            self.novelty_calculation.archive.archive.extend(ns_rules)
        else:
            self.novelty_calculation.archive(ns_rules, roh)

        return self._get_n_best_rules(ns_rules, n_rules)

    def _get_n_best_rules(self, rules: list[Rule], n: int):
        sorted_rules = sorted(rules, key=lambda ns_rule: (ns_rule.novelty_score_, ns_rule.experience_), reverse=True)
        return [sorted_rule for sorted_rule in sorted_rules][:n]

    def _get_optimized_rules(self, best_children: list[Rule], n_rules: int):
        chosen_rules = []

        for rule in best_children[:n_rules]:
            if hasattr(rule, "novelty_score_"):
                del rule.novelty_score_
            if hasattr(rule, "distance_"):
                del rule.distance_

            chosen_rules.append(rule)

        return chosen_rules
