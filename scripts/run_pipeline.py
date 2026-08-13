from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from globalcommerceiq.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the GlobalCommerceIQ pipeline")
    parser.add_argument(
        "--data",
        default=r"C:\Users\ohaya\Downloads\ecommerce_dataset_+1m.csv",
        help="Path to the local Kaggle CSV",
    )
    parser.add_argument("--max-customer-rows", type=int, default=250_000)
    args = parser.parse_args()
    run_pipeline(Path(args.data), ROOT, max_customer_rows=args.max_customer_rows)


if __name__ == "__main__":
    main()

