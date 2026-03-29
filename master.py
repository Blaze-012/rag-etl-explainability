from __future__ import annotations

import notebooks.notebook_1_ingest_A as notebook_1_ingest_A
import notebooks.notebook_2_transform_b as notebook_2_transform_B
import notebooks.notebook_3_transform_C as notebook_3_transform_C
import notebooks.notebook_4_unify as notebook_4_unify
from src.utils import OUTPUT_PATH


def main() -> None:
    print("=== RAG ETL POC: START ===")

    # This POC resets the output artifact on each run so repeated executions stay
    # easy to inspect without mixing old batches into the latest explanation path.
    if OUTPUT_PATH.exists():
        OUTPUT_PATH.unlink()
        print(f"[master] Removed existing output file: {OUTPUT_PATH}")

    print("[master] Step 1/4 -> notebook_1_ingest_A")
    dataset_a_df = notebook_1_ingest_A.run()

    print("[master] Step 2/4 -> notebook_2_transform_B")
    dataset_b_df = notebook_2_transform_B.run()

    print("[master] Step 3/4 -> notebook_3_transform_C")
    dataset_c_df = notebook_3_transform_C.run()

    print("[master] Step 4/4 -> notebook_4_unify")
    final_df = notebook_4_unify.run(
        df_a=dataset_a_df,
        df_b=dataset_b_df,
        df_c=dataset_c_df,
    )
    print(f"[master] Final dataset rows: {len(final_df)}")

    print("=== RAG ETL POC: COMPLETE ===")


if __name__ == "__main__":
    main()
