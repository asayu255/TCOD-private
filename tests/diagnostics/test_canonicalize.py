# -*- coding: utf-8 -*-
import unittest

from trinity.diagnostics.canonicalize import (
    INVALID_ACTION,
    canonical_action_token,
    canonicalize_action,
    normalize,
    parse_verb_args,
)

ADMISSIBLE = [
    "go to countertop 1",
    "take plate 1 from countertop 1",
    "put plate 1 in/on countertop 1",
    "open drawer 1",
    "heat egg 1 with microwave 1",
    "look",
    "help",
]


class TestNormalize(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(normalize("  Go  To   Countertop 1. "), "go to countertop 1")
        self.assertEqual(normalize("'look'"), "look")
        self.assertEqual(normalize(None), "")


class TestCanonicalize(unittest.TestCase):
    def test_exact_match(self):
        result = canonicalize_action("go to countertop 1", ADMISSIBLE)
        self.assertFalse(result["invalid"])
        self.assertEqual(result["admissible_index"], 0)
        self.assertEqual(result["canonical"], "go to countertop 1")

    def test_case_and_whitespace(self):
        result = canonicalize_action("  GO TO  countertop 1 ", ADMISSIBLE)
        self.assertFalse(result["invalid"])
        self.assertEqual(result["canonical"], "go to countertop 1")

    def test_invalid_action(self):
        result = canonicalize_action("grab the dish quickly", ADMISSIBLE)
        self.assertTrue(result["invalid"])
        self.assertEqual(result["canonical"], INVALID_ACTION)
        self.assertEqual(result["admissible_index"], -1)

    def test_empty_action(self):
        result = canonicalize_action("", ADMISSIBLE)
        self.assertTrue(result["invalid"])

    def test_help_never_matches(self):
        result = canonicalize_action("help", ADMISSIBLE)
        self.assertTrue(result["invalid"])

    def test_no_leak_property(self):
        """Canonical text is always env-provided or the INVALID marker."""
        allowed = set(ADMISSIBLE) | {INVALID_ACTION}
        for action in [
            "go to countertop 1",
            "Go To Countertop 1!",
            "grab it",
            "I will now take plate 1 from countertop 1, carefully",
            "",
        ]:
            result = canonicalize_action(action, ADMISSIBLE)
            self.assertIn(result["canonical"], allowed)


class TestVerbArgs(unittest.TestCase):
    def test_grammar_forms(self):
        cases = {
            "go to desk 1": ("go_to", ["desk 1"]),
            "take pencil 2 from shelf 5": ("take", ["pencil 2", "shelf 5"]),
            "move plate 1 to countertop 1": ("move", ["plate 1", "countertop 1"]),
            "put plate 1 in/on countertop 1": ("put", ["plate 1", "countertop 1"]),
            "heat egg 1 with microwave 1": ("heat", ["egg 1", "microwave 1"]),
            "cool wine 1 with fridge 1": ("cool", ["wine 1", "fridge 1"]),
            "clean plate 1 with sinkbasin 1": ("clean", ["plate 1", "sinkbasin 1"]),
            "slice bread 1 with knife 1": ("slice", ["bread 1", "knife 1"]),
            "open safe 1": ("open", ["safe 1"]),
            "close drawer 2": ("close", ["drawer 2"]),
            "examine mug 1": ("examine", ["mug 1"]),
            "use desklamp 1": ("use", ["desklamp 1"]),
            "look": ("look", []),
            "inventory": ("inventory", []),
        }
        for command, (verb, args) in cases.items():
            parsed = parse_verb_args(command)
            self.assertEqual(parsed["verb"], verb, command)
            self.assertEqual(parsed["args"], args, command)

    def test_fallback(self):
        parsed = parse_verb_args("dance wildly around")
        self.assertEqual(parsed["verb"], "dance")


class TestCanonicalToken(unittest.TestCase):
    def test_valid(self):
        result = canonicalize_action("take plate 1 from countertop 1", ADMISSIBLE)
        self.assertEqual(canonical_action_token(result), "<take|plate 1|countertop 1>")

    def test_invalid(self):
        result = canonicalize_action("nonsense", ADMISSIBLE)
        self.assertEqual(canonical_action_token(result), "<INVALID>")


if __name__ == "__main__":
    unittest.main()
