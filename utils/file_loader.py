import pandas as pd

def load_csv(file_path: str):
    """Load a CSV and do light validation. Returns a pandas DataFrame."""
    try:
        df = pd.read_csv(file_path)
        print(f"✅ Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns")
        print(f"📊 Columns: {', '.join(df.columns)}")
        return df
    except FileNotFoundError:
        print("❌ Error: File not found. Please check your path.")
    except pd.errors.EmptyDataError:
        print("❌ Error: File is empty.")
    except pd.errors.ParserError:
        print("❌ Error: Could not parse the CSV file.")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
