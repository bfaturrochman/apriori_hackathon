import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

def run_analysis(input_xlsx_path: str, output_xlsx_path: str) -> None:

    df = pd.read_excel(input_xlsx_path, sheet_name="Transaksi")


    df["Nama Produk"] = (
        df["Nama Produk"]
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    df = df.drop_duplicates(subset=["Kode Transaksi", "Nama Produk"])

    basket = (
            df.groupby(["Kode Transaksi", "Nama Produk"])["Nama Produk"]
            .count()
            .unstack()
            .fillna(0)
            .applymap(lambda x: 1 if x > 0 else 0)
        )

    frequent_itemsets = apriori(basket, min_support=0.05, use_colnames=True)
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.4)


    results = []
    for _, row in rules.iterrows():
        items = sorted(list(row["antecedents"].union(row["consequents"])))
        products = ";".join(items)
        results.append([products, row["lift"], row["confidence"]])

    df_out = pd.DataFrame(results, columns=["Products", "Lift", "Confidence"])

    df_out = (
        df_out.groupby("Products")
        .agg(Maximum_Lift=("Lift", "max"), Maximum_Confidence=("Confidence", "max"))
        .reset_index()
    )

    df_out = df_out.sort_values(
        ["Maximum_Lift", "Maximum_Confidence"],
        ascending=[False, False]
    ).reset_index(drop=True)

    df_out.insert(0, "Packaging Set ID", range(1, len(df_out) + 1))

    df_out.to_excel(output_xlsx_path, index=False, sheet_name="Packaging")
    
run_analysis("transaksi_dqmart.xlsx", "product_packaging.xlsx")