import joblib

from .config import MODEL_DIR
from .data_manager import DataManager
from .feature_engineering import FeatureEngineer
from .preprocessing import DataPreprocessor
from .train_models import Trainer


# ==========================================
# INPUT
# ==========================================

ticker = input("Ticker: ").upper()

print("\nLoading data...\n")

# ==========================================
# LOAD DATA
# ==========================================

manager = DataManager()
engine = FeatureEngineer()

df = manager.load_stock(ticker)
df = engine.create_features(df)

# ==========================================
# PREPROCESS
# ==========================================

processor = DataPreprocessor()

X_train, X_test, y_train, y_test = processor.train_test_split(df)

X_train_scaled, X_test_scaled = processor.scale(
    X_train,
    X_test
)

# ==========================================
# SAVE SCALER
# ==========================================

processor.save_scaler(
    f"{MODEL_DIR}/{ticker}_scaler.pkl"
)

# ==========================================
# TRAIN MODELS
# ==========================================

trainer = Trainer()

results = trainer.train(
    ticker=ticker,
    X_train=X_train_scaled,
    X_test=X_test_scaled,
    y_train=y_train,
    y_test=y_test,
)

# ==========================================
# RESULTS
# ==========================================

print("\n==============================")
print("MODEL BENCHMARK")
print("==============================")

print(results)

print("\n✅ Training Complete")