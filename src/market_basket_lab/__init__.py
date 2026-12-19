"""Market Basket Lab: analisis association rule mining dengan algoritma FP-Growth."""

from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import (
    DEFAULT_DATA_PATH,
    DEFAULT_OUTPUT_DIR,
    NON_PRODUCT_STOCK_CODES,
    benchmark_fpgrowth_vs_apriori,
    build_transactions,
    canonicalize_product_descriptions,
    clean_retail_data,
    encode_transactions_sparse,
    generate_rules,
    load_raw_data,
    mine_frequent_itemsets,
    recommend_products,
    run_country_comparison,
    run_full_pipeline,
    run_support_sensitivity,
    summarize_bidirectional_pairs,
)

__all__ = [
    "DEFAULT_DATA_PATH",
    "DEFAULT_OUTPUT_DIR",
    "NON_PRODUCT_STOCK_CODES",
    "benchmark_fpgrowth_vs_apriori",
    "build_transactions",
    "canonicalize_product_descriptions",
    "clean_retail_data",
    "encode_transactions_sparse",
    "generate_rules",
    "load_raw_data",
    "mine_frequent_itemsets",
    "recommend_products",
    "run_country_comparison",
    "run_full_pipeline",
    "run_support_sensitivity",
    "summarize_bidirectional_pairs",
    "main",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Jalankan pipeline FP-Growth association rule mining pada dataset Online Retail."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path file CSV Online Retail.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Direktori penyimpanan artefak.")
    parser.add_argument("--country", type=str, default="United Kingdom", help="Filter negara utama.")
    parser.add_argument("--min-support", type=float, default=0.02, help="Ambang minimum support.")
    parser.add_argument("--min-confidence", type=float, default=0.50, help="Ambang minimum confidence.")
    parser.add_argument("--min-lift", type=float, default=1.2, help="Ambang minimum lift.")
    parser.add_argument("--save-plots", action="store_true", help="Simpan grafik PNG ke output-dir/figures.")
    args = parser.parse_args()

    res = run_full_pipeline(
        data_path=args.data,
        output_dir=args.output_dir,
        country=args.country,
        min_support=args.min_support,
        min_confidence=args.min_confidence,
        min_lift=args.min_lift,
        save_outputs=True,
    )

    if args.save_plots:
        import matplotlib.pyplot as plt
        from . import plots

        fig_dir = args.output_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        chart_map = {
            "top_products.png": plots.plot_top_products(res["clean_df"]),
            "basket_size_distribution.png": plots.plot_basket_size_distribution(res["clean_df"]),
            "monthly_transactions.png": plots.plot_monthly_transactions(res["clean_df"]),
            "support_sensitivity.png": plots.plot_support_sensitivity(res["sensitivity_df"]),
            "benchmark_fpgrowth_vs_apriori.png": plots.plot_benchmark(res["benchmark_df"]),
            "rules_scatter.png": plots.plot_rules_scatter(res["rules"]),
            "rules_heatmap.png": plots.plot_itemset_lift_heatmap(res["rules"]),
            "rules_network.png": plots.plot_rules_network(res["rules"]),
        }
        for filename, fig in chart_map.items():
            fig.savefig(fig_dir / filename, dpi=150, bbox_inches="tight")
            plt.close(fig)

    print(f"Negara analisis  : {args.country}")
    print(f"Transaksi bersih : {len(res['transactions']):,} invoice | {res['basket_df'].shape[1]:,} produk unik")
    print(f"Frequent itemset : {len(res['frequent_itemsets']):,} (min_support={args.min_support})")
    print(f"Association rules: {len(res['rules']):,} (min_confidence={args.min_confidence}, min_lift={args.min_lift})")
    print(f"Hasil FP == Apr  : {res['benchmark_exact_match']}")
    print(f"Artefak disimpan : {args.output_dir.resolve()}")
