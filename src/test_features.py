from .data_manager import DataManager
from .feature_engineering import FeatureEngineer

manager = DataManager()

df = manager.load_stock("AAPL")

engine = FeatureEngineer()

features = engine.create_features(df)

print()

print("Rows :", features.shape[0])

print("Columns :", features.shape[1])

print()

print(features.columns.tolist())
