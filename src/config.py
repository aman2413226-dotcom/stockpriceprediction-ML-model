# ==========================================
# QuantStockAI Global Configuration
# ==========================================

# Portfolio
INITIAL_CAPITAL = 100000.0

# Trading Costs
COMMISSION = 0.001      # 0.10%
SLIPPAGE = 0.0005       # 0.05%

# Position Management
MAX_POSITION_SIZE = 1.0     # 100% of capital
ALLOW_SHORT = False

# Risk Management
STOP_LOSS = 0.05            # 5%
TAKE_PROFIT = 0.10          # 10%
MAX_DRAWDOWN = 0.20         # 20%

# Signal Thresholds
BUY_THRESHOLD = 0.003        # +1%
SELL_THRESHOLD = -0.003      # -1%

# Random Seed
RANDOM_STATE = 42

# Directories
MODEL_DIR = "models"
DATA_DIR = "data"
REPORT_DIR = "reports"