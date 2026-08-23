from .portfolio import Portfolio

p = Portfolio()

print("Initial")

p.summary(100)

print()

p.buy(100)

p.summary(105)

print()

p.sell(110)

p.summary(110)

print()

print(p.trade_history)
