import numpy as np
import pandas as pd
from src.config import DATA_RAW

def generate_dataset(n=100, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "loc": rng.integers(80, 2200, n),
        "cyclomatic_complexity": rng.integers(2, 45, n),
        "code_churn": rng.integers(0, 100, n),
        "commits": rng.integers(1, 80, n),
        "developers": rng.integers(1, 12, n),
        "past_bugs": rng.integers(0, 18, n),
        "test_coverage": rng.integers(35, 100, n),
    })
    # Deterministic illustrative labels; not real project observations.
    signal = (df.cyclomatic_complexity + df.code_churn * .5 +
              df.past_bugs * 2 + df.commits * .2 - df.test_coverage * .3)
    df["defective"] = 0
    df.loc[signal.nlargest(32).index, "defective"] = 1
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_RAW / "software_metrics.csv", index=False)
    print("Created 100 synthetic records:", df.defective.value_counts().to_dict())
    return df

if __name__ == "__main__":
    generate_dataset()
