import matplotlib.pyplot as plt
import pandas as pd


def chart_city_bar(tickets):

    metro_cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]

    closed_tickets = tickets.dropna(subset=["resolution_hours"])

    city_means = (
        closed_tickets[closed_tickets["city"].isin(metro_cities)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(metro_cities)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    city_means.plot(kind="bar", ax=ax)

    ax.set_title(
        f"Average Resolution Time by City (Overall Mean: {closed_tickets['resolution_hours'].mean():.2f} Hours)"
    )

    ax.set_xlabel("City")
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_ylim(bottom=0)

    return fig


def chart_resolution_hist(tickets):
    closed_tickets = tickets.dropna(subset=["resolution_hours"])

    fig, ax = plt.subplots(figsize=(9,5))
    ax.hist(closed_tickets["resolution_hours"], bins=10)
    ax.set_title("Distribution of Ticket Resolution Times (3492 Closed Tickets)")
    ax.set_xlabel("Resolution Time (Hours)")
    ax.set_ylabel("Number of Tickets")
    ax.set_ylim(bottom=0)

    return fig


def chart_corr_heatmap(features):
    corr = features.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10,8))
    im = ax.imshow(corr, cmap="coolwarm",vmin=-1,vmax=1, aspect="auto")
    fig.colorbar(im, ax=ax, label="Correlation Coefficient")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)
    ax.set_title("Subscriber Feature Correlation Matrix (15 Features)")
    fig.tight_layout()

    return fig