"""Load the NASA C-MAPSS files and create the Remaining Useful Life (RUL) labels."""
import pandas as pd

SETTINGS = ["setting_1", "setting_2", "setting_3"]
SENSORS = [f"sensor_{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + SETTINGS + SENSORS

# Number of operating conditions in each subset (from the NASA readme)
CONDITIONS = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}


def load_dataset(name, data_dir="data/raw"):
    """Return (train, test, true_rul) for one subset, e.g. name='FD001'."""
    def read(path):
        df = pd.read_csv(path, sep=r"\s+", header=None)
        df = df.iloc[:, :26]          # the files end each line with spaces -> drop empty columns
        df.columns = COLUMNS
        return df

    train = read(f"{data_dir}/train_{name}.txt")
    test = read(f"{data_dir}/test_{name}.txt")
    true_rul = pd.read_csv(f"{data_dir}/RUL_{name}.txt", header=None)[0]   # one value per test engine
    return train, test, true_rul


def add_train_rul(train):
    """Training engines run until failure, so RUL = last cycle - current cycle."""
    train = train.copy()
    last_cycle = train.groupby("unit")["cycle"].transform("max")
    train["RUL"] = last_cycle - train["cycle"]
    return train


def add_test_rul(test, true_rul):
    """Test engines stop BEFORE failure. NASA gives the RUL at the last recorded cycle,
    so RUL at an earlier cycle = given RUL + (last recorded cycle - current cycle)."""
    test = test.copy()
    rul_at_end = test["unit"].map(dict(zip(range(1, len(true_rul) + 1), true_rul)))
    last_cycle = test.groupby("unit")["cycle"].transform("max")
    test["RUL"] = rul_at_end + (last_cycle - test["cycle"])
    return test


def last_cycle_of_each_engine(df):
    """The official test evaluation uses only the final recorded cycle of each test engine."""
    return df[df["cycle"] == df.groupby("unit")["cycle"].transform("max")].sort_values("unit")
