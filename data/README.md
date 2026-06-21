# Data directory

Data is fetched live from GitHub at runtime — nothing is committed here.

To freeze a snapshot for reproducibility:

1. Download `official_data_en.csv` from a specific commit of the Vadimkin repo:
   https://github.com/Vadimkin/ukrainian-air-raid-sirens-dataset/blob/main/datasets/official_data_en.csv

2. Place it in this directory.

3. Pass the local path to `build_daily_table()`:
   ```python
   from src.data_loader import build_daily_table
   daily = build_daily_table(url="data/official_data_en.csv")
   ```
