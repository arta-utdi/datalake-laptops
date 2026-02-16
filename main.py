from pathlib import Path
from datetime import datetime
import pandas as pd


class LakehouseConfig:
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.data_dir = base_dir / "data"
        self.lakehouse_dir = base_dir / "lakehouse"

        self.bronze_dir = self.lakehouse_dir / "bronze"
        self.silver_dir = self.lakehouse_dir / "silver"
        self.gold_dir = self.lakehouse_dir / "gold"

    def ensure_directories(self):
        for folder in [self.bronze_dir, self.silver_dir, self.gold_dir]:
            folder.mkdir(parents=True, exist_ok=True)
            print(f"[OK] Directory ready: {folder}")


class BronzeLayer:
    """
    Convert csv ke parquet
    """
    def __init__(self, config: LakehouseConfig):
        self.config = config

    def ingest_csv_to_parquet(self, filename: str, output_name: str):
        input_path = self.config.data_dir / filename
        output_path = self.config.bronze_dir / output_name

        df = pd.read_csv(input_path)
        df["ingestion_date"] = datetime.utcnow()

        df.to_parquet(output_path, index=False)
        print(f"[BRONZE] Saved raw data → {output_path}")

        return output_path


class SilverLayer:
    """
    Layer untuk format dan pembersihan data
    """
    def __init__(self, config: LakehouseConfig):
        self.config = config

    @staticmethod
    def transform(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        df["RAM_GB"] = df["RAM"].str.extract(r"(\d+)").astype(float)
        df["SSD_GB"] = (
            df["SSD"]
            .str.extract(r"(\d+)")
            .astype(float)
            .fillna(0)
        )
        df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

        df = df.drop_duplicates(subset=["Name"])

        return df

    def process(self, bronze_file: Path, output_name: str):
        output_path = self.config.silver_dir / output_name

        df_raw = pd.read_parquet(bronze_file)
        df_clean = self.transform(df_raw)

        df_clean.to_parquet(output_path, index=False)
        print(f"[SILVER] Saved cleaned data → {output_path}")

        return output_path


class GoldLayer:
    """
    Business level gold layer analisa data.
    """

    def __init__(self, config: LakehouseConfig):
        self.config = config

    def _load_silver(self, silver_file: Path) -> pd.DataFrame:
        return pd.read_parquet(silver_file)

    def _save(self, df: pd.DataFrame, filename: str):
        output_path = self.config.gold_dir / filename
        df.to_parquet(output_path, index=False)
        print(f"[GOLD] Saved → {output_path}")
        return output_path

    def build_brand_models_summary(self, silver_file: Path):
        df = self._load_silver(silver_file)

        result = (
            df.groupby("Brand")
              .agg(
                  Avg_Price=("Price", "mean"),
                  Min_Price=("Price", "min"),
                  Max_Price=("Price", "max"),
                  Total_Models=("Name", "count")
              )
              .reset_index()
        )

        return self._save(result, "brand_models_summary.parquet")

    def build_price_to_performance(self, silver_file: Path):
        df = self._load_silver(silver_file)

        df["Performance_Score"] = (
            df["RAM_GB"] * 0.4 +
            df["SSD_GB"] * 0.3
        )

        df["Price_to_Performance"] = (
            df["Performance_Score"] / df["Price"]
        )

        result = df.sort_values(
            by="Price_to_Performance",
            ascending=False
        )[
            ["Brand", "Name", "Price",
             "RAM_GB", "SSD_GB",
             "Performance_Score",
             "Price_to_Performance"]
        ]

        return self._save(result, "price_to_performance.parquet")
    
    def build_ram_distribution(self, silver_file: Path):
        df = self._load_silver(silver_file)

        result = (
            df.groupby(["Brand", "RAM_GB"])
              .size()
              .reset_index(name="Model_Count")
              .sort_values(["Brand", "RAM_GB"])
        )

        return self._save(result, "ram_distribution.parquet")

    def build_storage_analysis(self, silver_file: Path):
        df = self._load_silver(silver_file)

        df["Storage_Tier"] = pd.cut(
            df["SSD_GB"],
            bins=[0, 256, 512, 1024, float("inf")],
            labels=["Entry", "Mid", "High", "Premium"]
        )

        result = (
            df.groupby(["Brand", "Storage_Tier"])
              .size()
              .reset_index(name="Model_Count")
        )

        return self._save(result, "storage_analysis.parquet")

    def run_all(self, silver_file: Path):
        self.build_brand_models_summary(silver_file)
        self.build_price_to_performance(silver_file)
        self.build_ram_distribution(silver_file)
        self.build_storage_analysis(silver_file)


class LakehousePipeline:
    """
    Orchestrates the full Bronze → Silver → Gold pipeline.
    """
    def __init__(self, base_dir: Path):
        self.config = LakehouseConfig(base_dir)
        self.bronze = BronzeLayer(self.config)
        self.silver = SilverLayer(self.config)
        self.gold = GoldLayer(self.config)

    def run(self):
        self.config.ensure_directories()

        bronze_file = self.bronze.ingest_csv_to_parquet(
            filename="laptop.csv",
            output_name="laptops_raw.parquet"
        )

        silver_file = self.silver.process(
            bronze_file=bronze_file,
            output_name="laptops_clean.parquet"
        )

        self.gold.run_all(silver_file)


class Presentation:
    def __init__(self, config: LakehouseConfig):
        self.config = config

    def read(self, filename: str) -> pd.DataFrame:
        path = self.config.gold_dir / filename

        if not path.exists():
            raise FileNotFoundError(f"Gold dataset not found: {path}")

        return pd.read_parquet(path)

    def print_report(
        self,
        filename: str,
        title: str = "",
        max_rows: int = 10,
        sort_by: str | None = None,
        descending: bool = False
    ):
        df = self.read(filename)

        if sort_by and sort_by in df.columns:
            df = df.sort_values(by=sort_by, ascending=not descending)

        print("\n" + "=" * 60)
        print(title.upper())
        print("=" * 60)
        print(df.head(max_rows).to_string(index=False))
        print(f"\nTotal rows: {len(df)}")
        print("=" * 60)



if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent

    pipeline = LakehousePipeline(BASE_DIR)
    pipeline.run()

    # Read from gold and print
    config = LakehouseConfig(BASE_DIR)
    reporter = Presentation(config)

    reporter.print_report(
        filename="price_to_performance.parquet",
        title="Top Price to Performance",
        max_rows=10,
        sort_by="Price_to_Performance",
        descending=True
    )

    reporter.print_report(
        filename="brand_models_summary.parquet",
        title="Brand Summary",
        sort_by="Total_Models",
        descending=True
    )
