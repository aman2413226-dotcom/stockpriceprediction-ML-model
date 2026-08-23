import plotly.graph_objects as go


def equity_chart(equity):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            y=equity,
            mode="lines",
            name="Portfolio",
            line=dict(width=3)
        )
    )

    fig.update_layout(
        title="Portfolio Equity Curve",
        template="plotly_dark",
        height=500,
        xaxis_title="Trading Days",
        yaxis_title="Portfolio Value ($)"
    )

    return fig


def price_chart(df):

    fig = go.Figure(
        data=[
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="Price"
            )
        ]
    )

    fig.update_layout(
        title="Price Chart",
        template="plotly_dark",
        height=600,
        xaxis_title="Date",
        yaxis_title="Price ($)"
    )

    return fig