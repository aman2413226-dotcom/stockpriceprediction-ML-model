import matplotlib.pyplot as plt


def plot_equity(equity):

    plt.figure(figsize=(14,6))

    plt.plot(
        equity,
        linewidth=2,
        label="Strategy"
    )

    plt.title("Portfolio Equity Curve")

    plt.xlabel("Trading Days")

    plt.ylabel("Portfolio Value ($)")

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.show()
