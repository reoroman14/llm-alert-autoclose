# Task 3 table1_data: data sources, filters and set sizes (from data/data_info.json and the plan).
import pandas as pd

from common import DATA, RESULTS, TABLES, load_json


def main():
    d = load_json(DATA / "data_info.json")
    plan = load_json(RESULTS / "plan.json")
    fs = d["final_sets"]
    mr = d["manual_reading"]
    rows = [
        ("Raw rows (original file = corrected file, row by row)", d["fix_file"]["rows"]),
        ("Rows normal in original labels", d["fix_file"]["normal_original"]),
        ("Rows normal in corrected labels (X-WAD fix)", d["fix_file"]["normal_fix"]),
        ("Requests with parameters, after exact de-duplication", d["exact_dedup"]["after"]),
        ("After near de-duplication: attack / normal", f"{d['after_dedup']['attack']} / {d['after_dedup']['normal']}"),
        ("Removed: in a Task 2 split or near duplicate of one", d["removed_task2_split_or_near_duplicate"]),
        ("Remaining: attack / normal", f"{d['remaining']['attack']} / {d['remaining']['normal']}"),
        ("Remaining normal, every row of its duplicate group normal in corrected labels", d["remaining"]["normal_and_fix_normal"]),
        ("Train side normal passing rule + corrected label (clean)", d["train_side_rule_and_fix"]),
        ("Pool side normal passing rule + corrected label (source A), read", mr["source_A_read"]),
        ("  of these read as ok (pool_normal)", mr["source_A_ok"]),
        ("Pool side normal passing rule, corrected label not normal (source B), read", mr["source_B_read"]),
        ("  of these read as ok / used (pool_normal_b)", f"{mr['source_B_ok']} / {mr['source_B_used']}"),
        ("train_ml_attack (250 per type)", fs["train_ml_attack"]),
        ("train_ml_normal_clean (target 1000)", fs["train_ml_normal_clean"]),
        ("train_ml_normal_raw (for M5_raw)", fs["train_ml_normal_raw"]),
        ("pool_attack (150 per type), scored", f"{fs['pool_attack']}, {plan['n_pool_attack']}"),
        ("pool_normal (strict) + pool_normal_b, scored", f"{fs['pool_normal']} + {fs['pool_normal_b']}, {plan['n_pool_normal_total']}"),
        ("mislabelled (label normal, clear payload by the rule)", fs["mislabelled"]),
    ]
    df = pd.DataFrame(rows, columns=["item", "count"])
    df["count"] = df["count"].astype(str)
    df.to_csv(TABLES / "table1_data.csv", index=False)
    with open(TABLES / "table1_data.tex", "w", encoding="utf-8") as f:
        f.write(df.to_latex(index=False, escape=True, caption="Task 3 data: SR-BH 2020, same filters as Task 2, "
                            "no request of any Task 2 split.", label="tab:table1_data"))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
