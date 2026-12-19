"""Reusable FP-Growth association rule mining pipeline for the Online Retail dataset."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

DEFAULT_DATA_PATH = Path("data/Online Retail.csv")
DEFAULT_OUTPUT_DIR = Path("outputs")

# Kode stok administratif / non-produk pada dataset Online Retail (UCI).
NON_PRODUCT_STOCK_CODES: frozenset[str] = frozenset(
    {
        "POST",
        "DOT",
        "M",
        "m",
        "C2",
        "D",
        "S",
        "BANK CHARGES",
        "AMAZONFEE",
        "CRUK",
        "B",
        "PADS",
        "ADJUST",
        "ADJUST2",
        "TEST001",
        "TEST002",
        "SP1002",
    }
)

# Pola deskripsi non-produk (dicocokkan case-insensitive).
NON_PRODUCT_DESCRIPTION_PATTERNS: tuple[str, ...] = (
    r"gift voucher",
    r"^adjust bad debt$",
    r"^manual$",
    r"^postage$",
    r"^dotcom postage$",
    r"^carriage$",
    r"^bank charges$",
    r"^amazon fee$",
    r"^cruk commission$",
    r"^discount$",
    r"^samples$",
)


def _format_itemset(items: frozenset[str]) -> str:
    return ", ".join(sorted(str(x) for x in items))


def _record_audit_step(
    audit_rows: list[dict[str, Any]],
    step: str,
    frame: pd.DataFrame,
    prev_rows: int | None,
) -> int:
    curr_rows = int(len(frame))
    removed = 0 if prev_rows is None else prev_rows - curr_rows
    audit_rows.append(
        {
            "step": step,
            "rows_remaining": curr_rows,
            "rows_removed": removed,
            "unique_invoices": int(frame["InvoiceNo"].nunique()) if "InvoiceNo" in frame else 0,
            "unique_descriptions": (
                int(frame["Description"].nunique(dropna=True)) if "Description" in frame else 0
            ),
            "unique_stockcodes": (
                int(frame["StockCode"].nunique(dropna=True)) if "StockCode" in frame else 0
            ),
        }
    )
    return curr_rows


def load_raw_data(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Memuat dataset Online Retail mentah dengan tipe kolom yang rapi."""
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {data_path}")

    df = pd.read_csv(data_path)
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    if "Country" in df.columns:
        df["Country"] = df["Country"].astype(str).str.strip()
    if "InvoiceDate" in df.columns:
        df["InvoiceDate_dt"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    return df


def canonicalize_product_descriptions(df: pd.DataFrame) -> pd.DataFrame:
    """Menyamakan deskripsi produk per StockCode menggunakan deskripsi paling sering muncul."""
    out = df.copy()
    valid = out.dropna(subset=["StockCode", "Description"])
    if valid.empty:
        return out

    mode_map = (
        valid.groupby(["StockCode", "Description"], sort=False)
        .size()
        .rename("cnt")
        .reset_index()
        .sort_values(["StockCode", "cnt", "Description"], ascending=[True, False, True])
        .drop_duplicates(subset=["StockCode"], keep="first")
        .set_index("StockCode")["Description"]
    )
    out["Description"] = out["StockCode"].map(mode_map).fillna(out["Description"])
    return out


def clean_retail_data(
    df: pd.DataFrame,
    country: str | None = "United Kingdom",
    exclude_non_products: bool = True,
    canonicalize_descriptions: bool = True,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Membersihkan dataset Online Retail dan mengembalikan (clean_df, audit_df)."""
    audit_rows: list[dict[str, Any]] = []
    work = df.copy()
    work["InvoiceNo"] = work["InvoiceNo"].astype(str).str.strip()
    work["StockCode"] = work["StockCode"].astype(str).str.strip()
    if "Country" in work.columns:
        work["Country"] = work["Country"].astype(str).str.strip()

    prev = _record_audit_step(audit_rows, "Data mentah", work, None)

    # 1. Hapus duplikat baris persis (gunakan kolom asli bila tersedia)
    if drop_duplicates:
        raw_cols = [c for c in df.columns if c != "InvoiceDate_dt"]
        work = work.drop_duplicates(subset=raw_cols).copy()
        prev = _record_audit_step(audit_rows, "Hapus duplikat baris persis", work, prev)

    # 2. Hapus transaksi pembatalan (diawali 'C') dan non-numerik (mis. 'A' = bad debt adjustment)
    is_regular_invoice = work["InvoiceNo"].str.match(r"^\d+$", na=False)
    work = work[is_regular_invoice].copy()
    prev = _record_audit_step(
        audit_rows, "Hapus invoice pembatalan/adjustment (C*, A*)", work, prev
    )

    # 3. Hapus Quantity <= 0 dan UnitPrice <= 0
    work = work[work["Quantity"] > 0].copy()
    prev = _record_audit_step(audit_rows, "Hapus Quantity <= 0", work, prev)

    work = work[work["UnitPrice"] > 0].copy()
    prev = _record_audit_step(audit_rows, "Hapus UnitPrice <= 0", work, prev)

    # 4. Hapus Description kosong dan rapikan spasi berlebih
    work = work[work["Description"].notna()].copy()
    work["Description"] = (
        work["Description"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    )
    work = work[work["Description"] != ""].copy()
    prev = _record_audit_step(audit_rows, "Hapus Description kosong & normalisasi spasi", work, prev)

    # 5. Hapus kode stok / deskripsi non-produk (ongkir, fee, voucher, manual, sampel, dll.)
    if exclude_non_products:
        sc_upper = work["StockCode"].str.upper()
        non_prod_upper = {code.upper() for code in NON_PRODUCT_STOCK_CODES}
        desc_pattern = "|".join(NON_PRODUCT_DESCRIPTION_PATTERNS)
        mask_non_prod = (
            sc_upper.isin(non_prod_upper)
            | sc_upper.str.startswith("GIFT_")
            | work["Description"].str.contains(desc_pattern, case=False, regex=True, na=False)
        )
        work = work[~mask_non_prod].copy()
        prev = _record_audit_step(audit_rows, "Hapus item non-produk (POST, DOT, M, gift, dll.)", work, prev)

    # 6. Kanonisasi nama produk per StockCode (mengatasi variasi nama seperti RETROSPOT vs SPOTTY)
    if canonicalize_descriptions:
        work = canonicalize_product_descriptions(work)
        prev = _record_audit_step(audit_rows, "Kanonisasi Description per StockCode", work, prev)

    # 7. Filter negara bila diminta
    if country is not None:
        work = work[work["Country"] == country].copy()
        prev = _record_audit_step(audit_rows, f"Filter negara: {country}", work, prev)

    if "InvoiceDate_dt" not in work.columns and "InvoiceDate" in work.columns:
        work["InvoiceDate_dt"] = pd.to_datetime(work["InvoiceDate"], errors="coerce")

    work["Revenue"] = work["Quantity"] * work["UnitPrice"]
    audit_df = pd.DataFrame(audit_rows)
    return work.reset_index(drop=True), audit_df


def build_transactions(
    clean_df: pd.DataFrame,
    item_col: str = "Description",
    invoice_col: str = "InvoiceNo",
    min_items: int = 1,
) -> list[list[str]]:
    """Mengelompokkan dataframe bersih menjadi daftar transaksi unik per invoice."""
    grouped = (
        clean_df.groupby(invoice_col, sort=True)[item_col]
        .apply(lambda s: sorted(set(s.astype(str))))
        .tolist()
    )
    if min_items > 1:
        grouped = [tx for tx in grouped if len(tx) >= min_items]
    return grouped


def encode_transactions_sparse(
    transactions: Sequence[Sequence[str]],
) -> tuple[pd.DataFrame, TransactionEncoder]:
    """Mengonversi daftar transaksi menjadi matriks biner sparse bool."""
    if not transactions:
        raise ValueError("Daftar transaksi kosong.")
    te = TransactionEncoder()
    sparse_mat = te.fit(transactions).transform(transactions, sparse=True)
    basket_df = pd.DataFrame.sparse.from_spmatrix(sparse_mat, columns=te.columns_)
    return basket_df, te


def mine_frequent_itemsets(
    basket_df: pd.DataFrame,
    min_support: float = 0.02,
    max_len: int | None = None,
    algorithm: str = "fpgrowth",
) -> pd.DataFrame:
    """Menambang frequent itemsets menggunakan FP-Growth atau Apriori."""
    algo = algorithm.lower()
    if algo == "fpgrowth":
        fi = fpgrowth(
            basket_df,
            min_support=min_support,
            use_colnames=True,
            max_len=max_len,
        )
    elif algo == "apriori":
        fi = apriori(
            basket_df,
            min_support=min_support,
            use_colnames=True,
            max_len=max_len,
            low_memory=True,
        )
    else:
        raise ValueError(f"Algoritma tidak dikenal: {algorithm!r}. Gunakan 'fpgrowth' atau 'apriori'.")

    if fi.empty:
        return pd.DataFrame(columns=["support", "itemsets", "length", "support_count", "items_str"])

    fi = fi.copy()
    fi["length"] = fi["itemsets"].apply(len)
    fi["support_count"] = np.rint(fi["support"] * len(basket_df)).astype(int)
    fi["items_str"] = fi["itemsets"].apply(_format_itemset)
    fi = fi.sort_values(["support", "length", "items_str"], ascending=[False, True, True]).reset_index(drop=True)
    return fi


def generate_rules(
    frequent_itemsets: pd.DataFrame,
    num_transactions: int,
    metric: str = "confidence",
    min_threshold: float = 0.5,
    min_lift: float | None = 1.2,
    min_zhangs: float | None = None,
) -> pd.DataFrame:
    """Membentuk association rules dan menambahkan kolom string yang mudah dibaca."""
    if frequent_itemsets.empty or (frequent_itemsets["length"] >= 2).sum() == 0:
        return pd.DataFrame()

    rules = association_rules(
        frequent_itemsets[["support", "itemsets"]],
        num_itemsets=num_transactions,
        metric=metric,
        min_threshold=min_threshold,
    )
    if rules.empty:
        return rules

    if min_lift is not None:
        rules = rules[rules["lift"] >= min_lift].copy()
    if min_zhangs is not None and "zhangs_metric" in rules.columns:
        rules = rules[rules["zhangs_metric"] >= min_zhangs].copy()

    if rules.empty:
        return rules

    rules = rules.copy()
    rules["antecedents_str"] = rules["antecedents"].apply(_format_itemset)
    rules["consequents_str"] = rules["consequents"].apply(_format_itemset)
    rules["antecedent_len"] = rules["antecedents"].apply(len)
    rules["consequent_len"] = rules["consequents"].apply(len)
    rules["rule_len"] = rules["antecedent_len"] + rules["consequent_len"]
    rules["support_count"] = np.rint(rules["support"] * num_transactions).astype(int)
    rules["rule"] = rules["antecedents_str"] + " -> " + rules["consequents_str"]

    rules = rules.sort_values(
        ["lift", "confidence", "support"], ascending=[False, False, False]
    ).reset_index(drop=True)
    return rules


def run_support_sensitivity(
    basket_df: pd.DataFrame,
    min_supports: Sequence[float] = (0.05, 0.04, 0.03, 0.025, 0.02, 0.015),
    rule_min_confidence: float = 0.5,
    rule_min_lift: float = 1.2,
    max_len: int | None = None,
) -> pd.DataFrame:
    """Menganalisis sensitivitas jumlah itemset, rules, dan waktu terhadap nilai min_support."""
    rows: list[dict[str, Any]] = []
    n_tx = len(basket_df)

    for sup in min_supports:
        t0 = time.perf_counter()
        fi = mine_frequent_itemsets(basket_df, min_support=sup, max_len=max_len, algorithm="fpgrowth")
        elapsed = time.perf_counter() - t0
        rules = generate_rules(
            fi,
            num_transactions=n_tx,
            metric="confidence",
            min_threshold=rule_min_confidence,
            min_lift=rule_min_lift,
        )
        rows.append(
            {
                "min_support": float(sup),
                "min_tx_count": int(np.ceil(sup * n_tx)),
                "n_itemsets": int(len(fi)),
                "n_singletons": int((fi["length"] == 1).sum()) if not fi.empty else 0,
                "n_pairs_plus": int((fi["length"] >= 2).sum()) if not fi.empty else 0,
                "max_len": int(fi["length"].max()) if not fi.empty else 0,
                "n_rules": int(len(rules)),
                "elapsed_sec": round(elapsed, 4),
            }
        )
    return pd.DataFrame(rows)


def benchmark_fpgrowth_vs_apriori(
    basket_df: pd.DataFrame,
    min_support: float = 0.025,
    max_len: int | None = 3,
    repeats: int = 1,
) -> tuple[pd.DataFrame, bool]:
    """Membandingkan waktu eksekusi FP-Growth vs Apriori dan memvalidasi kesamaan hasil."""
    records: list[dict[str, Any]] = []
    results: dict[str, pd.DataFrame] = {}

    for algo in ("fpgrowth", "apriori"):
        times: list[float] = []
        fi = pd.DataFrame()
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            fi = mine_frequent_itemsets(
                basket_df,
                min_support=min_support,
                max_len=max_len,
                algorithm=algo,
            )
            times.append(time.perf_counter() - t0)
        results[algo] = fi
        records.append(
            {
                "algorithm": "FP-Growth" if algo == "fpgrowth" else "Apriori",
                "min_support": float(min_support),
                "max_len": max_len,
                "n_itemsets": int(len(fi)),
                "elapsed_sec": float(np.median(times)),
            }
        )

    fp_map = dict(zip(results["fpgrowth"]["itemsets"], results["fpgrowth"]["support"]))
    ap_map = dict(zip(results["apriori"]["itemsets"], results["apriori"]["support"]))
    exact_match = set(fp_map.keys()) == set(ap_map.keys()) and all(
        np.isclose(fp_map[k], ap_map[k], rtol=0.0, atol=1e-12) for k in fp_map
    )

    bench_df = pd.DataFrame(records)
    fp_time = bench_df.loc[bench_df["algorithm"] == "FP-Growth", "elapsed_sec"].iloc[0]
    bench_df["speedup_vs_fpgrowth"] = bench_df["elapsed_sec"] / max(fp_time, 1e-9)
    return bench_df, bool(exact_match)


def summarize_bidirectional_pairs(rules_df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Merangkum pasangan produk timbal-balik (A -> B dan B -> A) dengan Lift tertinggi."""
    if rules_df.empty:
        return pd.DataFrame()

    pair_rules = rules_df[(rules_df["antecedent_len"] == 1) & (rules_df["consequent_len"] == 1)].copy()
    if pair_rules.empty:
        return pd.DataFrame()

    lookup: dict[tuple[str, str], pd.Series] = {}
    for _, row in pair_rules.iterrows():
        key = (row["antecedents_str"], row["consequents_str"])
        lookup[key] = row

    seen: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []
    for (a, b), r_ab in lookup.items():
        if (b, a) in lookup and (b, a) not in seen and (a, b) not in seen:
            r_ba = lookup[(b, a)]
            seen.add((a, b))
            rows.append(
                {
                    "item_a": a,
                    "item_b": b,
                    "pair_support": float(r_ab["support"]),
                    "support_count": int(r_ab["support_count"]),
                    "conf_a_to_b": float(r_ab["confidence"]),
                    "conf_b_to_a": float(r_ba["confidence"]),
                    "lift": float(r_ab["lift"]),
                    "kulczynski": float(r_ab["kulczynski"]) if "kulczynski" in r_ab else np.nan,
                }
            )
    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows)
        .sort_values(["lift", "pair_support"], ascending=[False, False])
        .head(top_n)
        .reset_index(drop=True)
    )


def recommend_products(
    rules_df: pd.DataFrame,
    basket_items: Iterable[str],
    top_n: int = 5,
    sort_by: str = "lift",
) -> pd.DataFrame:
    """Memberikan rekomendasi produk cross-selling berdasarkan isi keranjang saat ini."""
    if rules_df.empty:
        return pd.DataFrame()

    cart = {str(item).strip() for item in basket_items if str(item).strip()}
    if not cart:
        return pd.DataFrame()

    # Aturan cocok bila seluruh antecedent ada di keranjang dan ada consequent belum di keranjang
    mask = rules_df["antecedents"].apply(lambda ant: ant.issubset(cart)) & rules_df[
        "consequents"
    ].apply(lambda cons: len(cons - cart) > 0)
    matched = rules_df.loc[mask].copy()
    if matched.empty:
        return pd.DataFrame()

    matched["recommended_item"] = matched["consequents"].apply(
        lambda cons: ", ".join(sorted(cons - cart))
    )
    sort_cols = [sort_by, "confidence", "support"] if sort_by != "confidence" else ["confidence", "lift", "support"]
    matched = matched.sort_values(sort_cols, ascending=[False, False, False])
    matched = matched.drop_duplicates(subset=["recommended_item"], keep="first")

    cols = [
        "recommended_item",
        "antecedents_str",
        "support",
        "confidence",
        "lift",
        "zhangs_metric",
        "conviction",
    ]
    available = [c for c in cols if c in matched.columns]
    return matched[available].head(top_n).reset_index(drop=True)


def run_country_comparison(
    raw_df: pd.DataFrame,
    countries: Sequence[tuple[str, float, float]] = (
        ("United Kingdom", 0.02, 0.50),
        ("Germany", 0.05, 0.50),
        ("France", 0.05, 0.50),
        ("EIRE", 0.07, 0.50),
    ),
    min_lift: float = 1.2,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Menjalankan FP-Growth per negara untuk membandingkan pola lintas pasar."""
    summary_rows: list[dict[str, Any]] = []
    country_rules: dict[str, pd.DataFrame] = {}

    for country, min_sup, min_conf in countries:
        c_df, _ = clean_retail_data(raw_df, country=country)
        tx = build_transactions(c_df, min_items=1)
        basket_df, _ = encode_transactions_sparse(tx)
        fi = mine_frequent_itemsets(basket_df, min_support=min_sup, algorithm="fpgrowth")
        rules = generate_rules(
            fi,
            num_transactions=len(basket_df),
            metric="confidence",
            min_threshold=min_conf,
            min_lift=min_lift,
        )
        country_rules[country] = rules
        top_rule = rules.iloc[0]["rule"] if not rules.empty else "-"
        top_lift = float(rules.iloc[0]["lift"]) if not rules.empty else np.nan
        summary_rows.append(
            {
                "country": country,
                "n_invoices": len(tx),
                "n_products": int(basket_df.shape[1]),
                "avg_basket_size": round(float(np.mean([len(t) for t in tx])), 2),
                "min_support": min_sup,
                "min_confidence": min_conf,
                "n_itemsets": int(len(fi)),
                "n_rules": int(len(rules)),
                "top_rule_by_lift": top_rule,
                "top_lift": round(top_lift, 2) if np.isfinite(top_lift) else np.nan,
            }
        )

    return pd.DataFrame(summary_rows), country_rules


def _serialize_itemsets_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("itemsets", "antecedents", "consequents"):
        if col in out.columns:
            out[col] = out[col].apply(_format_itemset)
    return out


def run_full_pipeline(
    data_path: str | Path = DEFAULT_DATA_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    country: str = "United Kingdom",
    min_support: float = 0.02,
    min_confidence: float = 0.50,
    min_lift: float = 1.2,
    benchmark_support: float = 0.025,
    benchmark_max_len: int = 3,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Menjalankan pipeline FP-Growth end-to-end dan opsional menyimpan artefak CSV."""
    raw_df = load_raw_data(data_path)
    clean_df, audit_df = clean_retail_data(raw_df, country=country)
    transactions = build_transactions(clean_df, min_items=1)
    basket_df, _ = encode_transactions_sparse(transactions)

    frequent_itemsets = mine_frequent_itemsets(basket_df, min_support=min_support, algorithm="fpgrowth")
    rules = generate_rules(
        frequent_itemsets,
        num_transactions=len(basket_df),
        metric="confidence",
        min_threshold=min_confidence,
        min_lift=min_lift,
    )
    sensitivity_df = run_support_sensitivity(
        basket_df,
        min_supports=(0.05, 0.04, 0.03, 0.025, 0.02, 0.015),
        rule_min_confidence=min_confidence,
        rule_min_lift=min_lift,
    )
    benchmark_df, exact_match = benchmark_fpgrowth_vs_apriori(
        basket_df,
        min_support=benchmark_support,
        max_len=benchmark_max_len,
    )
    bidirectional_df = summarize_bidirectional_pairs(rules, top_n=15)
    country_summary_df, country_rules = run_country_comparison(raw_df, min_lift=min_lift)

    if save_outputs:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        audit_df.to_csv(out_dir / "cleaning_audit.csv", index=False)
        _serialize_itemsets_df(frequent_itemsets).to_csv(out_dir / "frequent_itemsets_uk.csv", index=False)
        _serialize_itemsets_df(rules).to_csv(out_dir / "association_rules_uk.csv", index=False)
        sensitivity_df.to_csv(out_dir / "support_sensitivity_uk.csv", index=False)
        benchmark_df.to_csv(out_dir / "benchmark_fpgrowth_vs_apriori.csv", index=False)
        bidirectional_df.to_csv(out_dir / "bidirectional_pairs_uk.csv", index=False)
        country_summary_df.to_csv(out_dir / "country_comparison.csv", index=False)

    return {
        "raw_df": raw_df,
        "clean_df": clean_df,
        "audit_df": audit_df,
        "transactions": transactions,
        "basket_df": basket_df,
        "frequent_itemsets": frequent_itemsets,
        "rules": rules,
        "sensitivity_df": sensitivity_df,
        "benchmark_df": benchmark_df,
        "benchmark_exact_match": exact_match,
        "bidirectional_df": bidirectional_df,
        "country_summary_df": country_summary_df,
        "country_rules": country_rules,
    }
