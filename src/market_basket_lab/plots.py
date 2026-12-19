"""Visualisasi analisis market basket dan FP-Growth menggunakan Matplotlib & Seaborn."""

from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch

sns.set_theme(style="whitegrid", context="notebook", palette="deep")

PALETTE_PRIMARY = "#1f6f8b"
PALETTE_ACCENT = "#e07a5f"
PALETTE_DARK = "#1a374d"
PALETTE_MUTED = "#6c757d"


def _wrap_label(text: str, width: int = 20, max_lines: int = 2) -> str:
    lines = textwrap.wrap(str(text), width=width)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = textwrap.shorten(lines[-1], width=width, placeholder="…")
    return "\n".join(lines)


def _shorten(text: str, width: int = 34) -> str:
    return textwrap.shorten(str(text), width=width, placeholder="…")


def plot_top_products(clean_df: pd.DataFrame, top_n: int = 15) -> Figure:
    """Bar chart produk yang paling sering muncul di invoice unik."""
    counts = (
        clean_df.groupby("Description")["InvoiceNo"]
        .nunique()
        .nlargest(top_n)
        .sort_values(ascending=True)
    )
    total_invoices = clean_df["InvoiceNo"].nunique()
    pct = counts / total_invoices * 100

    fig, ax = plt.subplots(figsize=(10, 6.2))
    bars = ax.barh([_shorten(x, 38) for x in counts.index], counts.values, color=PALETTE_PRIMARY)
    ax.set_title(f"Top {top_n} Produk Terpopuler Berdasarkan Jumlah Invoice Unik (UK)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Jumlah Invoice Unik")
    ax.set_ylabel("")
    for bar, count, p in zip(bars, counts.values, pct.values):
        ax.text(
            bar.get_width() + max(counts.values) * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,} ({p:.1f}%)",
            va="center",
            fontsize=8.5,
            color=PALETTE_DARK,
        )
    ax.set_xlim(0, max(counts.values) * 1.18)
    sns.despine(left=True)
    fig.tight_layout()
    return fig


def plot_basket_size_distribution(clean_df: pd.DataFrame, max_display: int = 80) -> Figure:
    """Histogram distribusi ukuran keranjang belanja (produk unik per invoice)."""
    basket_sizes = clean_df.groupby("InvoiceNo")["Description"].nunique()
    median_val = float(basket_sizes.median())
    mean_val = float(basket_sizes.mean())
    p95 = float(basket_sizes.quantile(0.95))

    clipped = basket_sizes[basket_sizes <= max_display]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.hist(clipped, bins=40, color=PALETTE_PRIMARY, edgecolor="white", alpha=0.88)
    ax.axvline(median_val, color=PALETTE_ACCENT, linestyle="--", linewidth=2, label=f"Median: {median_val:.0f} item")
    ax.axvline(mean_val, color="#2a9d8f", linestyle=":", linewidth=2, label=f"Rata-rata: {mean_val:.1f} item")
    ax.set_title(
        f"Distribusi Ukuran Keranjang Transaksi UK (≤ {max_display} item; P95 = {p95:.0f}, Maks = {basket_sizes.max():,})",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Jumlah Produk Unik per Invoice")
    ax.set_ylabel("Jumlah Invoice")
    ax.legend(frameon=True)
    sns.despine()
    fig.tight_layout()
    return fig


def plot_monthly_transactions(clean_df: pd.DataFrame) -> Figure:
    """Tren bulanan jumlah invoice unik dan total revenue (UK)."""
    work = clean_df.copy()
    if "InvoiceDate_dt" not in work.columns:
        work["InvoiceDate_dt"] = pd.to_datetime(work["InvoiceDate"], errors="coerce")
    if "Revenue" not in work.columns:
        work["Revenue"] = work["Quantity"] * work["UnitPrice"]
    work["YearMonth"] = work["InvoiceDate_dt"].dt.to_period("M").astype(str)

    monthly = (
        work.groupby("YearMonth")
        .agg(invoices=("InvoiceNo", "nunique"), revenue=("Revenue", "sum"))
        .reset_index()
    )

    fig, ax1 = plt.subplots(figsize=(10.5, 4.6))
    ax1.bar(monthly["YearMonth"], monthly["invoices"], color=PALETTE_PRIMARY, alpha=0.85, label="Jumlah Invoice")
    ax1.set_ylabel("Jumlah Invoice Unik", color=PALETTE_PRIMARY)
    ax1.tick_params(axis="x", rotation=35)

    ax2 = ax1.twinx()
    ax2.plot(
        monthly["YearMonth"],
        monthly["revenue"] / 1000.0,
        color=PALETTE_ACCENT,
        marker="o",
        linewidth=2.2,
        label="Revenue (£ ribu)",
    )
    ax2.set_ylabel("Revenue (£ ribu)", color=PALETTE_ACCENT)
    ax2.grid(False)

    ax1.set_title("Tren Bulanan Transaksi dan Revenue (UK, Des 2010 – Des 2011)", fontsize=12.5, fontweight="bold", pad=12)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True)
    fig.tight_layout()
    return fig


def plot_support_sensitivity(sensitivity_df: pd.DataFrame) -> Figure:
    """Kurva sensitivitas min_support terhadap jumlah itemsets, rules, dan runtime."""
    df_s = sensitivity_df.sort_values("min_support")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    axes[0].plot(df_s["min_support"], df_s["n_itemsets"], marker="o", linewidth=2.2, color=PALETTE_PRIMARY, label="Frequent Itemsets")
    axes[0].plot(df_s["min_support"], df_s["n_rules"], marker="s", linewidth=2.2, color=PALETTE_ACCENT, label="Association Rules")
    axes[0].set_title("Jumlah Itemset & Rules vs min_support", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("min_support")
    axes[0].set_ylabel("Jumlah")
    axes[0].invert_xaxis()
    axes[0].legend(frameon=True)

    axes[1].plot(df_s["min_support"], df_s["elapsed_sec"], marker="D", linewidth=2.2, color="#2a9d8f")
    axes[1].set_title("Waktu Eksekusi FP-Growth vs min_support", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("min_support")
    axes[1].set_ylabel("Waktu Eksekusi (detik)")
    axes[1].set_ylim(0, max(df_s["elapsed_sec"].max() * 1.16, 0.5))
    axes[1].invert_xaxis()
    for _, row in df_s.iterrows():
        axes[1].annotate(f"{row['elapsed_sec']:.2f}s", (row["min_support"], row["elapsed_sec"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

    sns.despine()
    fig.tight_layout()
    return fig


def plot_benchmark(benchmark_df: pd.DataFrame) -> Figure:
    """Bar chart perbandingan runtime FP-Growth vs Apriori."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    colors = [PALETTE_PRIMARY if a == "FP-Growth" else PALETTE_ACCENT for a in benchmark_df["algorithm"]]
    bars = ax.bar(benchmark_df["algorithm"], benchmark_df["elapsed_sec"], color=colors, width=0.52)

    max_t = float(benchmark_df["elapsed_sec"].max())
    for bar, (_, row) in zip(bars, benchmark_df.iterrows()):
        speed_txt = f"{row['elapsed_sec']:.3f} s"
        if row["algorithm"] != "FP-Growth":
            ratio = float(row["speedup_vs_fpgrowth"])
            if ratio > 1.02:
                speed_txt += f"\n({ratio:.2f}× lebih lambat dari FP-Growth)"
            elif ratio < 0.98:
                speed_txt += f"\n({1.0 / max(ratio, 1e-9):.2f}× lebih cepat dari FP-Growth)"
            else:
                speed_txt += "\n(≈ sama cepat)"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max_t * 0.03,
            speed_txt,
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=PALETTE_DARK,
        )

    sup = benchmark_df["min_support"].iloc[0]
    mlen = benchmark_df["max_len"].iloc[0]
    n_it = benchmark_df["n_itemsets"].iloc[0]
    ax.set_ylim(0, max_t * 1.25)
    ax.set_ylabel("Waktu Eksekusi (detik)")
    ax.set_title(
        f"Benchmark FP-Growth vs Apriori (min_support={sup}, max_len={mlen}, {n_it:,} itemsets)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    sns.despine()
    fig.tight_layout()
    return fig


def plot_rules_scatter(rules_df: pd.DataFrame, top_highlight: int = 5) -> Figure:
    """Scatter plot Support vs Confidence dengan warna mewakili Lift."""
    fig, ax = plt.subplots(figsize=(10, 6))
    sc = ax.scatter(
        rules_df["support"],
        rules_df["confidence"],
        c=rules_df["lift"],
        s=np.clip(rules_df["lift"] * 22, 35, 320),
        cmap="viridis",
        alpha=0.82,
        edgecolors="white",
        linewidth=0.6,
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Lift")

    # Pilih satu aturan per pasangan itemset agar label tidak tumpang-tindih
    top_df = rules_df.sort_values("lift", ascending=False).copy()
    top_df["_pair_key"] = top_df.apply(
        lambda r: frozenset([r["antecedents_str"], r["consequents_str"]]), axis=1
    )
    top_df = top_df.drop_duplicates(subset=["_pair_key"], keep="first").head(top_highlight)
    offsets = [(10, 10), (10, -24), (-165, 10), (10, 14), (-160, -24)]
    for i, (_, row) in enumerate(top_df.iterrows()):
        ant_tag = " ".join(str(row["antecedents_str"]).split()[:2])
        con_tag = " ".join(str(row["consequents_str"]).split()[:2])
        if row["antecedent_len"] > 1:
            ant_tag = f"({row['antecedent_len']} item) {ant_tag}"
        if row["consequent_len"] > 1:
            con_tag = f"({row['consequent_len']} item) {con_tag}"
        label = f"{ant_tag} → {con_tag}\n(lift={row['lift']:.1f})"
        ox, oy = offsets[i % len(offsets)]
        ax.annotate(
            label,
            (row["support"], row["confidence"]),
            textcoords="offset points",
            xytext=(ox, oy),
            fontsize=7.6,
            color=PALETTE_DARK,
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.7, "alpha": 0.7},
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#bbbbbb", "alpha": 0.9},
        )

    ax.set_title("Peta Association Rules: Support vs Confidence (Warna & Ukuran = Lift)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Support")
    ax.set_ylabel("Confidence")
    sns.despine()
    fig.tight_layout()
    return fig


def plot_itemset_lift_heatmap(rules_df: pd.DataFrame, top_items: int = 12) -> Figure:
    """Heatmap Lift untuk aturan 1-ke-1 di antara item yang paling sering muncul di rules."""
    pair_rules = rules_df[(rules_df["antecedent_len"] == 1) & (rules_df["consequent_len"] == 1)].copy()
    if pair_rules.empty:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "Tidak ada aturan 1-ke-1 untuk ditampilkan.", ha="center", va="center")
        ax.axis("off")
        return fig

    all_items = pd.concat([pair_rules["antecedents_str"], pair_rules["consequents_str"]])
    top_list = list(all_items.value_counts().head(top_items).index)
    sub = pair_rules[
        pair_rules["antecedents_str"].isin(top_list) & pair_rules["consequents_str"].isin(top_list)
    ]
    mat = sub.pivot_table(
        index="antecedents_str",
        columns="consequents_str",
        values="lift",
        aggfunc="max",
    )
    mat.index = [_shorten(x, 38) for x in mat.index]
    mat.columns = [_shorten(x, 38) for x in mat.columns]

    fig, ax = plt.subplots(figsize=(10.5, 7.8))
    sns.heatmap(
        mat,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        linewidths=0.5,
        cbar_kws={"label": "Lift"},
        ax=ax,
    )
    ax.set_title("Matriks Lift Aturan 1-ke-1 Antar Produk Terhubung", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Consequent (Dibeli Juga)")
    ax.set_ylabel("Antecedent (Jika Membeli)")
    ax.tick_params(axis="x", rotation=40, labelsize=8.2)
    ax.tick_params(axis="y", rotation=0, labelsize=8.2)
    fig.tight_layout()
    return fig


def plot_rules_network(rules_df: pd.DataFrame, top_n: int = 18) -> Figure:
    """Graf jaringan berarah dari top association rules 1-ke-1 (tanpa dependency networkx)."""
    pair_rules = (
        rules_df[(rules_df["antecedent_len"] == 1) & (rules_df["consequent_len"] == 1)]
        .sort_values(["lift", "confidence"], ascending=[False, False])
        .head(top_n)
        .copy()
    )
    if pair_rules.empty:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "Tidak ada aturan 1-ke-1 untuk ditampilkan.", ha="center", va="center")
        ax.axis("off")
        return fig

    nodes = sorted(set(pair_rules["antecedents_str"]) | set(pair_rules["consequents_str"]))
    n_nodes = len(nodes)
    angles = np.linspace(0, 2 * np.pi, n_nodes, endpoint=False)
    radius = 1.0
    pos = {node: (radius * np.cos(a), radius * np.sin(a)) for node, a in zip(nodes, angles)}

    degree: dict[str, int] = {node: 0 for node in nodes}
    for _, row in pair_rules.iterrows():
        degree[row["antecedents_str"]] += 1
        degree[row["consequents_str"]] += 1

    fig, ax = plt.subplots(figsize=(11, 9))
    cmap = plt.get_cmap("plasma")
    norm = plt.Normalize(vmin=pair_rules["lift"].min(), vmax=pair_rules["lift"].max())

    for _, row in pair_rules.iterrows():
        src, dst = row["antecedents_str"], row["consequents_str"]
        x1, y1 = pos[src]
        x2, y2 = pos[dst]
        color = cmap(norm(row["lift"]))
        width = 0.9 + 2.6 * ((row["lift"] - pair_rules["lift"].min()) / max(pair_rules["lift"].max() - pair_rules["lift"].min(), 1e-6))
        arrow = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            connectionstyle="arc3,rad=0.14",
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=width,
            color=color,
            alpha=0.78,
            shrinkA=18,
            shrinkB=18,
        )
        ax.add_patch(arrow)

    for node, (x, y) in pos.items():
        size = 260 + degree[node] * 140
        ax.scatter(x, y, s=size, color=PALETTE_PRIMARY, edgecolors="white", linewidth=1.6, zorder=5)
        ha = "left" if x >= 0 else "right"
        offset_x = 0.09 if x >= 0 else -0.09
        offset_y = 0.06 if y >= 0 else -0.06
        ax.text(
            x + offset_x,
            y + offset_y,
            _wrap_label(node, width=22, max_lines=2),
            fontsize=7.8,
            fontweight="bold",
            color=PALETTE_DARK,
            ha=ha,
            va="center",
            zorder=6,
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#d0d0d0", "alpha": 0.9},
        )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.68, pad=0.04)
    cbar.set_label("Lift")

    ax.set_xlim(-1.95, 1.95)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Graf Jaringan Top {len(pair_rules)} Association Rules (1-ke-1, Diurutkan Berdasarkan Lift)", fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig
