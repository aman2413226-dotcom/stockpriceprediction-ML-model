from .data_manager import DataManager

manager = DataManager()

ticker = input(
    "Enter Stock Symbol (Example: AAPL, MSFT, TSLA): "
).upper()

manager.download_stock(ticker)

print("Done.")
