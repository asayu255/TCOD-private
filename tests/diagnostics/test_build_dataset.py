# -*- coding: utf-8 -*-
import os
import tempfile
import unittest

from tests.diagnostics.make_fixtures import generate
from trinity.diagnostics.build_dataset import build, make_parser


class TestBuildDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.log_dir = os.path.join(cls._tmp.name, "logs")
        cls.out_dir = os.path.join(cls._tmp.name, "dataset")
        generate(cls.log_dir)
        args = make_parser().parse_args(
            [
                "--teacher-logs",
                os.path.join(cls.log_dir, "teacher"),
                "--student-logs",
                os.path.join(cls.log_dir, "student"),
                "--out",
                cls.out_dir,
                "--history-window",
                "4",
            ]
        )
        cls.dataset_path = build(args)
        import pandas as pd

        cls.df = pd.read_parquet(cls.dataset_path)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_all_levels_present(self):
        self.assertEqual(
            set(self.df["level"].unique()), {"L1", "L2", "L3", "L4", "L5"}
        )

    def test_row_count_consistency(self):
        # one row per (turn, level): equal counts across levels
        counts = self.df.groupby("level").size()
        self.assertEqual(counts.nunique(), 1)

    def test_labels(self):
        self.assertTrue(
            (self.df[self.df["policy"] == "teacher"]["label"] == 1).all()
        )
        self.assertTrue(
            (self.df[self.df["policy"] == "student"]["label"] == 0).all()
        )

    def test_no_game_file_in_both_splits(self):
        by_game = self.df.groupby("game_file")["split"].nunique()
        self.assertTrue((by_game == 1).all())

    def test_both_classes_in_both_splits(self):
        for split in ("train", "test"):
            sub = self.df[self.df["split"] == split]
            self.assertEqual(sub["label"].nunique(), 2, split)

    def test_split_determinism(self):
        with tempfile.TemporaryDirectory() as tmp2:
            args = make_parser().parse_args(
                [
                    "--teacher-logs",
                    os.path.join(self.log_dir, "teacher"),
                    "--student-logs",
                    os.path.join(self.log_dir, "student"),
                    "--out",
                    tmp2,
                ]
            )
            import pandas as pd

            df2 = pd.read_parquet(build(args))
            merged = self.df[["game_file", "split"]].drop_duplicates().merge(
                df2[["game_file", "split"]].drop_duplicates(),
                on="game_file",
            )
            self.assertTrue((merged["split_x"] == merged["split_y"]).all())

    def test_eval_excluded_by_default(self):
        self.assertFalse(self.df["is_eval"].any())

    def test_b2f_absolute_depth(self):
        b2f = self.df[
            (self.df["workflow"] == "tcod_b2f") & (self.df["level"] == "L3")
        ]
        self.assertFalse(b2f.empty)
        self.assertTrue((b2f["checkpoint_step"] > 0).all())
        self.assertTrue(
            (b2f["abs_env_step"] == b2f["checkpoint_step"] + b2f["turn_index"]).all()
        )

    def test_l3_text_contains_replay_actions(self):
        b2f = self.df[
            (self.df["workflow"] == "tcod_b2f")
            & (self.df["level"] == "L3")
            & (self.df["turn_index"] == 0)
        ]
        text = b2f.iloc[0]["text"]
        self.assertIn("<go_to|countertop 1>", text)

    def test_invalid_action_flagged(self):
        invalid = self.df[(self.df["level"] == "L3") & self.df["invalid_action"]]
        self.assertFalse(invalid.empty)
        self.assertIn("<INVALID>", invalid.iloc[0]["text"])

    def test_stratification_columns(self):
        students = self.df[self.df["policy"] == "student"]
        self.assertGreaterEqual(students["step_bucket"].nunique(), 2)
        teacher = self.df[self.df["policy"] == "teacher"]
        self.assertEqual(set(teacher["step_bucket"].unique()), {"ref"})

    def test_meta_written(self):
        self.assertTrue(os.path.exists(os.path.join(self.out_dir, "meta.json")))


if __name__ == "__main__":
    unittest.main()
