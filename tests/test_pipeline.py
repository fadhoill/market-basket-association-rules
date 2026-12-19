"""Unit tests for the FP-Growth market basket pipeline."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from market_basket_lab.pipeline import (
    benchmark_fpgrowth_vs_apriori,
    build_transactions,
    clean_retail_data,
    encode_transactions_sparse,
    generate_rules,
    mine_frequent_itemsets,
    recommend_products,
    summarize_bidirectional_pairs,
)


def _sample_raw_df() -> pd.DataFrame:
    rows = [
        # Valid duplicate row (should deduplicate to 1)
        ("100001", "20725", "  LUNCH BAG RED RETROSPOT  ", 2, "12/1/2010 8:26", 1.65, 17850.0, "United Kingdom"),
        ("100001", "20725", "  LUNCH BAG RED RETROSPOT  ", 2, "12/1/2010 8:26", 1.65, 17850.0, "United Kingdom"),
        # Second variant of StockCode 20725 (should canonicalize to majority description)
        ("100002", "20725", "LUNCH BAG RED SPOTTY", 1, "12/1/2010 8:30", 1.65, 17851.0, "United Kingdom"),
        ("100003", "20725", "LUNCH BAG RED RETROSPOT", 3, "12/1/2010 9:00", 1.65, 17852.0, "United Kingdom"),
        # Invalid rows that must be removed
        ("C100004", "20725", "LUNCH BAG RED RETROSPOT", -1, "12/1/2010 9:05", 1.65, 17852.0, "United Kingdom"),
        ("A563185", "B", "Adjust bad debt", 1, "12/1/2010 9:10", 100.0, None, "United Kingdom"),
        ("100005", "20725", "LUNCH BAG RED RETROSPOT", 0, "12/1/2010 9:15", 1.65, 17853.0, "United Kingdom"),
        ("100006", "20725", "LUNCH BAG RED RETROSPOT", 1, "12/1/2010 9:20", 0.0, 17853.0, "United Kingdom"),
        ("100007", "20725", None, 1, "12/1/2010 9:25", 1.65, 17853.0, "United Kingdom"),
        # Non-product stock codes and voucher description
        ("100008", "POST", "POSTAGE", 1, "12/1/2010 9:30", 18.0, 17854.0, "United Kingdom"),
        ("100009", "DOT", "DOTCOM POSTAGE", 1, "12/1/2010 9:35", 20.0, 17854.0, "United Kingdom"),
        ("100010", "gift_0001_20", "Dotcomgiftshop Gift Voucher £20.00", 1, "12/1/2010 9:40", 16.67, 17854.0, "United Kingdom"),
        ("100011", "22016", "Dotcomgiftshop Gift Voucher £100.00", 1, "12/1/2010 9:45", 83.33, 17854.0, "United Kingdom"),
        # Non-UK valid row
        ("100012", "20725", "LUNCH BAG RED RETROSPOT", 4, "12/1/2010 9:50", 1.65, 12583.0, "France"),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "InvoiceNo",
            "StockCode",
            "Description",
            "Quantity",
            "InvoiceDate",
            "UnitPrice",
            "CustomerID",
            "Country",
        ],
    )


class TestMarketBasketPipeline(unittest.TestCase):
    def test_clean_retail_data_filters_and_canonicalizes(self) -> None:
        raw = _sample_raw_df()
        clean_uk, audit = clean_retail_data(raw, country="United Kingdom")
        self.assertEqual(len(clean_uk), 3)
        self.assertEqual(set(clean_uk["InvoiceNo"]), {"100001", "100002", "100003"})
        self.assertEqual(clean_uk["Description"].nunique(), 1)
        self.assertEqual(clean_uk["Description"].iloc[0], "LUNCH BAG RED RETROSPOT")
        self.assertEqual(audit.iloc[0]["rows_remaining"], len(raw))
        self.assertEqual(audit.iloc[-1]["rows_remaining"], 3)
        self.assertTrue((clean_uk["Revenue"] > 0).all())

        clean_all, _ = clean_retail_data(raw, country=None)
        self.assertEqual(len(clean_all), 4)

    def test_fpgrowth_matches_apriori_and_generates_rules(self) -> None:
        transactions = [
            ["tea", "cup", "saucer"],
            ["tea", "cup", "saucer", "cake"],
            ["tea", "cup", "saucer"],
            ["tea", "cake"],
            ["bag", "wallet"],
            ["bag", "wallet", "keychain"],
            ["bag", "keychain"],
            ["lamp"],
        ]
        basket_df, _ = encode_transactions_sparse(transactions)
        self.assertTrue(isinstance(basket_df.dtypes.iloc[0], pd.SparseDtype))

        bench_df, exact_match = benchmark_fpgrowth_vs_apriori(basket_df, min_support=0.25, max_len=None)
        self.assertTrue(exact_match)
        self.assertEqual(set(bench_df["algorithm"]), {"FP-Growth", "Apriori"})

        fi = mine_frequent_itemsets(basket_df, min_support=0.25, algorithm="fpgrowth")
        rules = generate_rules(fi, num_transactions=len(basket_df), metric="confidence", min_threshold=0.6, min_lift=1.2)
        self.assertFalse(rules.empty)
        self.assertTrue((rules["lift"] >= 1.2).all())
        self.assertTrue((rules["confidence"] >= 0.6).all())

        # Check bidirectional pairs include (cup, saucer)
        bi = summarize_bidirectional_pairs(rules, top_n=10)
        self.assertFalse(bi.empty)
        pair_sets = {frozenset([r["item_a"], r["item_b"]]) for _, r in bi.iterrows()}
        self.assertIn(frozenset(["cup", "saucer"]), pair_sets)

        # Check recommendation excludes items already in cart
        recs = recommend_products(rules, basket_items=["cup"], top_n=5)
        self.assertFalse(recs.empty)
        self.assertNotIn("cup", set(recs["recommended_item"]))

    def test_build_transactions_deduplicates_and_filters_min_items(self) -> None:
        df = pd.DataFrame(
            {
                "InvoiceNo": ["1", "1", "1", "2"],
                "Description": ["A", "A", "B", "C"],
            }
        )
        tx_all = build_transactions(df, min_items=1)
        self.assertEqual(tx_all, [["A", "B"], ["C"]])
        tx_multi = build_transactions(df, min_items=2)
        self.assertEqual(tx_multi, [["A", "B"]])

    def test_empty_transactions_and_bad_algorithm_raise(self) -> None:
        with self.assertRaises(ValueError):
            encode_transactions_sparse([])

        basket_df, _ = encode_transactions_sparse([["A", "B"], ["A", "C"]])
        with self.assertRaises(ValueError):
            mine_frequent_itemsets(basket_df, min_support=0.5, algorithm="invalid")


if __name__ == "__main__":
    unittest.main()
