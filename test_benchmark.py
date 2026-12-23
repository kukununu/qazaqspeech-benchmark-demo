import unittest

from benchmark import ROOT, markers, render, report, score
from text_ops import normalize, restore


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_data = report()

    def test_fixture(self):
        rows = self.run_data["turns"]
        self.assertEqual(len(rows), 231)
        self.assertEqual(len({x["phrase"] for x in rows}), 30)
        self.assertEqual(self.run_data["seconds"], 2700)
        self.assertEqual({x["language"] for x in rows}, {"kk", "ru"})

    def test_metrics(self):
        self.assertEqual(
            self.run_data["metrics"],
            {
                "wer": 5.33,
                "cer": 1.91,
                "rtf": 0.0414,
                "word_errors": 234,
                "words": 4388,
                "char_errors": 556,
                "chars": 29107,
            },
        )

    def test_speeds(self):
        self.assertEqual([x["median"] for x in self.run_data["speed"]], [4.841, 3.595])
        self.assertEqual([float(x["wer"]) for x in self.run_data["trace"]], [6.04] * 6)

    def test_unicode(self):
        self.assertEqual(normalize(" ҚАЗАҚ,   Русский!  "), "қазақ русский")
        self.assertEqual(normalize("ё"), normalize("е\u0308"))

    def test_word_errors(self):
        self.assertEqual(score("бір", "екі үш", 1, 1)["wer"], 200)
        self.assertEqual(score("тест", "", 10, 1)["wer"], 100)
        with self.assertRaises(ValueError):
            score("", "test", 1, 1)
        with self.assertRaises(ValueError):
            score("a", "a", 0, 1)

    def test_punctuation(self):
        words = "бүгін біз оқимыз"
        self.assertEqual(normalize(restore(words, "Бүгін біз оқимыз! Рақмет.")), words)

    def test_markers(self):
        self.assertEqual(
            markers("один два", "один"), {"ref_marks": [1], "hyp_marks": []}
        )
        self.assertEqual(markers("бір", "бір екі"), {"ref_marks": [], "hyp_marks": [1]})

    def test_html(self):
        self.assertEqual(
            render(self.run_data), (ROOT / "report.html").read_text(encoding="utf8")
        )
