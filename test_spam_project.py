import unittest
from itertools import combinations

import numpy as np

from spam_project import DATA_PATH, Keyword, SpamFilter, clean_text, greedy_keywords, load_data, split_data


class SpamProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.stats = load_data(DATA_PATH)
        cls.train, cls.test = split_data(cls.data)
        cls.model = SpamFilter(cls.train)

    def test_cleaning_and_empty_message(self):
        self.assertEqual(clean_text("HELLO, the world! 100% NOT for you."), "hello world not")
        result = self.model.explain("برای پیام غیرانگلیسی")
        self.assertEqual(result.known_terms, 0)
        self.assertEqual(result.keywords, [])
        self.assertAlmostEqual(result.log_odds, self.model.prior)

    def test_data_split_and_vocabulary(self):
        self.assertEqual(self.stats["raw_rows"], 5574)
        self.assertEqual(len(self.train) + len(self.test), len(self.data))
        self.assertEqual(len(self.test) / len(self.data), 0.30)
        self.assertFalse(set(self.train["text"]) & set(self.test["text"]))
        train_words = set(" ".join(self.train["text"]).split())
        self.assertEqual(train_words, set(self.model.words))

    def test_greedy_matches_exhaustive_search_and_tiebreak(self):
        weights = [("zed", 3), ("bee", -4), ("ant", 4), ("yak", 0), ("fox", 5)]
        terms = [Keyword(word, 1, float(weight), float(weight)) for word, weight in weights]
        chosen = greedy_keywords(terms, 2)
        self.assertEqual([term.word for term in chosen], ["fox", "ant"])
        objective = lambda subset: sum(abs(term.weight) for term in subset)
        self.assertEqual(objective(chosen), max(map(objective, combinations(terms, 2))))
        self.assertEqual(greedy_keywords(terms, 0), [])

    def test_explanation_reconstructs_log_odds(self):
        for row in self.test.head(75).itertuples(index=False):
            with self.subTest(line=row.source_line):
                result = self.model.explain(row.raw_text)
                total = result.prior_log_odds + sum(term.weight for term in result.keywords) + result.other_weight
                self.assertTrue(np.isclose(total, result.log_odds, atol=1e-10, rtol=0))
                self.assertEqual(result.label, "spam" if result.log_odds > 0 else "ham")
                for term in result.keywords:
                    self.assertAlmostEqual(term.weight, term.count * term.llr)


if __name__ == "__main__":
    unittest.main()
