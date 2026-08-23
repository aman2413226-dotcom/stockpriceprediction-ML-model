from .strategy import TradingStrategy

strategy = TradingStrategy()

tests = [
    0.025,
    0.011,
    0.005,
    0.0,
    -0.005,
    -0.011,
    -0.03
]

for t in tests:

    signal = strategy.get_signal(t)

    print(
        f"{t:>7.3%}  ->  {strategy.signal_name(signal)}"
    )
