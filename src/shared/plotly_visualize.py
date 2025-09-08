def plot_wealth_path_plotly(data, columns, labels, title, ylabel, xlabel, width=900, height=500, log_scale=True):
    import plotly.graph_objects as go

    fig = go.Figure()

    for col, label in zip(columns, labels):
        fig.add_trace(go.Scatter(
            x=data.index,
            y=data[col],
            mode='lines',
            name=label
        ))

    fig.update_layout(
        title=title,
        xaxis_title=xlabel,
        yaxis_title=ylabel,
        yaxis_type='log' if log_scale else 'linear',  # Flexible y-axis scale
        template='plotly_white',
        width=width,
        height=height,
        legend=dict(
            orientation="h",           # horizontal legend
            yanchor="bottom",
            y=1.08,                    # move legend higher above plot area
            xanchor="center",
            x=0.5,
            font=dict(size=14)
        ),
        margin=dict(t=130)  # further increase top margin for legend and title
    )

    return fig