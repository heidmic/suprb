from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.utils import shuffle as apply_shuffle

from suprb import SupRB
from suprb import rule
from suprb.logging.combination import CombinedLogger
from suprb.logging.default import DefaultLogger
from suprb.logging.stdout import StdoutLogger
from suprb.optimizer.solution import ga
from suprb.optimizer.rule import ns
from suprb.rule.matching import OrderedBound
from suprb.utils import check_random_state
import unittest

import numpy as np

from suprb.utils import check_random_state
from suprb.optimizer.rule.ns.novelty_calculation import (
    NoveltyCalculation,
    ProgressiveMinimalCriteria,
    NoveltyFitnessBiased,
    NoveltyFitnessPareto,
)
from suprb.optimizer.rule.ns.novelty_search_type import (
    NoveltySearchType,
    LocalCompetition,
    MinimalCriteria,
)
from suprb.optimizer.rule.ns.archive import ArchiveNone, ArchiveNovel, ArchiveRandom
import inspect
import itertools


class TestNoveltySearch(unittest.TestCase):
    """Test Novelty Search Implementation based on Higdon Gramacy Lee"""

    def setup_test_example(self):

        n_samples = 1000
        random_state = 42
        random_state_ = check_random_state(random_state)

        X = np.linspace(0, 20, num=n_samples)
        y = np.zeros(n_samples)
        y[X < 10] = np.sin(np.pi * X[X < 10] / 5) + 0.2 * np.cos(4 * np.pi * X[X < 10] / 5)
        y[X >= 10] = X[X >= 10] / 10 - 1
        y += random_state_.normal(scale=0.1, size=n_samples)
        X = X.reshape((-1, 1))
        X, y = apply_shuffle(X, y, random_state=random_state)

        self.X = MinMaxScaler(feature_range=(-1, 1)).fit_transform(X)
        self.y = StandardScaler().fit_transform(y.reshape((-1, 1))).reshape((-1,))

    def setup_base_model(self):
        from suprb import optimizer

        self.model = SupRB(
            rule_discovery=ns.NoveltySearch(
                init=rule.initialization.HalfnormInit(),
                selection=optimizer.rule.selection.RouletteWheel(),
            ),
            solution_composition=ga.GeneticAlgorithm(),
            matching_type=OrderedBound(np.array([])),
            n_iter=2,
            n_rules=8,
            verbose=10,
            logger=CombinedLogger([("stdout", StdoutLogger()), ("default", DefaultLogger())]),
        )

    def setup_novelty_search_params(self):

        novelty_calculation_types = [
            NoveltyCalculation,
            ProgressiveMinimalCriteria,
            NoveltyFitnessPareto,
            NoveltyFitnessBiased,
        ]

        novelty_search_types = [
            NoveltySearchType(),
            MinimalCriteria(min_examples_matched=10),
            LocalCompetition(max_neighborhood_range=15),
        ]

        archive_types = [ArchiveNovel(), ArchiveRandom(), ArchiveNone()]

        self.combined_ns_params = list(
            itertools.product(novelty_calculation_types, novelty_search_types, archive_types)
        )

    def setUp(self) -> None:
        self.setup_test_example()
        self.setup_novelty_search_params()

        return super().setUp()

    def filter_kwargs(self, dict_to_filter, kwargs_dict):
        sig = inspect.signature(kwargs_dict)
        filter_keys = [param.name for param in sig.parameters.values() if param.kind == param.POSITIONAL_OR_KEYWORD]
        return {filter_key: dict_to_filter[filter_key] for filter_key in filter_keys}

    def setup_kwargs(self, ns_search_type, archive_type, novelty_calculation_type):
        kwargs_dict = dict(
            novelty_bias=0.33,
            novelty_search_type=ns_search_type,
            archive=archive_type,
            k_neighbor=20,
        )

        self.kwargs = self.filter_kwargs(kwargs_dict, novelty_calculation_type)

    def test_smoke_test(self):
        for (
            novelty_calculation_type,
            ns_search_type,
            archive_type,
        ) in self.combined_ns_params:
            self.setup_base_model()
            self.setup_kwargs(ns_search_type, archive_type, novelty_calculation_type)

            print(f"\n\nChecking... {novelty_calculation_type.__name__} {self.kwargs}")

            try:
                self.model.rule_discovery.novelty_calculation = novelty_calculation_type(**self.kwargs)
                self.assertTrue(True),
                print("PASSED [Model Generation]\n")
            except:
                self.assertTrue(False), f"FAILED! Model generation with this config: {self.kwargs}"

            try:
                self.model.fit(self.X, self.y)
                self.assertTrue(True),
                print("PASSED [Model fit]\n")
            except:
                self.assertTrue(False), f"FAILED! Model fit with this config: {self.kwargs}"


if __name__ == "__main__":
    unittest.main()


class TestMinimalCriteria(unittest.TestCase):
    """Threshold of minimal criteria novelty search: min(percentile, minimum)."""

    def setUp(self):
        from sklearn.linear_model import Ridge
        from suprb.rule import Rule

        random_state = check_random_state(0)
        self.X = random_state.uniform(-1, 1, size=(300, 1))
        self.y = np.sin(3 * self.X[:, 0])
        self.rules = []
        for i in range(12):
            rule = Rule(
                match=OrderedBound(np.array([[-1.0, -1.0 + 0.01 * (i * i + 1)]])),
                input_space=np.array([[-1.0, 1.0]]),
                model=Ridge(alpha=0.01),
                fitness=lambda r: 0.0,
            )
            self.rules.append(rule.fit(self.X, self.y))
        self.counts = np.array([np.count_nonzero(r.match_set_) for r in self.rules])
        self.p25 = np.percentile(self.counts, 25)
        # the data makes both bounds matter
        self.assertTrue(self.counts.min() < 5 < self.p25 < 15)

    def kept(self, mc):
        return [i for i, r in enumerate(self.rules) if any(r is k for k in mc.filter_rules(self.rules))]

    def test_defaults(self):
        mc = MinimalCriteria()
        self.assertEqual(mc.get_params(), dict(min_examples_matched="auto", max_filtered_percentile=25))
        default = ns.NoveltySearch().novelty_calculation.novelty_search_type
        self.assertIsInstance(default, MinimalCriteria)
        self.assertEqual(default.min_examples_matched, "auto")

    def test_auto_minimum_is_number_of_model_parameters(self):
        mc = MinimalCriteria()
        self.assertEqual(mc.minimum(self.rules[0]), 2)  # one feature + intercept
        self.assertEqual(self.kept(mc), [i for i, c in enumerate(self.counts) if c >= 2])

    def test_fixed_minimum_below_percentile(self):
        self.assertEqual(self.kept(MinimalCriteria(5)), [i for i, c in enumerate(self.counts) if c >= 5])

    def test_percentile_caps_minimum(self):
        kept = self.kept(MinimalCriteria(1000))
        self.assertEqual(kept, [i for i, c in enumerate(self.counts) if c >= self.p25])
        self.assertGreaterEqual(len(kept), 9)  # at most ~25 % filtered
        self.assertEqual(len(self.kept(MinimalCriteria(1000, max_filtered_percentile=0))), 12)
        self.assertEqual(len(self.kept(MinimalCriteria(0))), 12)

    def test_validation(self):
        for bad in (
            MinimalCriteria(-1),
            MinimalCriteria("all"),
            MinimalCriteria(1.5),
            MinimalCriteria(True),
            MinimalCriteria("auto", 101),
            MinimalCriteria("auto", -1),
        ):
            with self.assertRaises(ValueError):
                bad.filter_rules(self.rules)
        self.assertEqual(MinimalCriteria().filter_rules([]), [])
