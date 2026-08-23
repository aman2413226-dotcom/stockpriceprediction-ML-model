import plotly.graph_objects as go


def equity_chart(equity_df):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=equity_df.index,
            y=equity_df["Portfolio"],
            mode="lines",
            name="Portfolio",
            line=dict(
                color="#00CC96",
                width=3
            )
        )
    )

    fig.update_layout(

        template="plotly_dark",

        height=450,

        title="Portfolio Equity Curve",

        xaxis_title="Trading Days",

        yaxis_title="Portfolio Value ($)",

        hovermode="x unified",

        margin=dict(
            l=20,
            r=20,
            t=50,
            b=20
        ),

        showlegend=False
    )

    return fig