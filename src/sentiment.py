import pandas as pd


class TechnicalSentiment:

    def analyze(self, row):

        score = 0

        # RSI
        if row["RSI"] < 30:
            score += 2
        elif row["RSI"] > 70:
            score -= 2

        # SMA 20
        if row["Adj Close"] > row["SMA_20"]:
            score += 1
        else:
            score -= 1

        # SMA 50
        if row["Adj Close"] > row["SMA_50"]:
            score += 1
        else:
            score -= 1

        # SMA 200
        if row["Adj Close"] > row["SMA_200"]:
            score += 2
        else:
            score -= 2

        # MACD
        if row["MACD"] > row["MACD_SIGNAL"]:
            score += 2
        else:
            score -= 2

        # Volume
        if row["Volume"] > row["Volume_SMA_20"]:
            score += 1

        if score >= 4:
            mood = "Bullish"

        elif score <= -4:
            mood = "Bearish"

        else:
            mood = "Neutral"

        return mood, score