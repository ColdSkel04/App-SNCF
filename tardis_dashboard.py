import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import joblib


def init():
    st.set_page_config(page_title="Tardis Dashboard", layout="wide")
    st.sidebar.title("Menu")
    if "dep" not in st.session_state:
        st.session_state["dep"] = None
    if "arr" not in st.session_state:
        st.session_state["arr"] = None
    if "model" not in st.session_state:
        st.session_state["model"] = joblib.load("model.joblib")


def get_journey():
    departure_stations = df["Departure station"].dropna().unique().tolist()
    arrival_stations = df["Arrival station"].dropna().unique().tolist()
    departure_stations.sort()
    arrival_stations.sort()
    departure_stations = ["None", "Any"] + departure_stations
    arrival_stations = ["None", "Any"] + arrival_stations
    departure_box = st.selectbox(
        "Departure station", departure_stations, filter_mode="prefix"
    )
    arrival_box = st.selectbox(
        "Arrival station", arrival_stations, filter_mode="prefix"
    )
    st.session_state["dep"] = departure_box
    st.session_state["arr"] = arrival_box


def is_valid(value):
    try:
        int(value)
        return True
    except ValueError:
        return False


def get_delay(row, pct_delay):
    if is_valid(row["Pct delay due to external causes"]):
        pct_delay[0] += int(row["Pct delay due to external causes"])
    if is_valid(row["Pct delay due to infrastructure"]):
        pct_delay[1] += int(row["Pct delay due to infrastructure"])
    if is_valid(row["Pct delay due to traffic management"]):
        pct_delay[2] += int(row["Pct delay due to traffic management"])
    if is_valid(row["Pct delay due to rolling stock"]):
        pct_delay[3] += int(row["Pct delay due to rolling stock"])
    if is_valid(row["Pct delay due to station management and equipment reuse"]):
        pct_delay[4] += int(
            row["Pct delay due to station management and equipment reuse"]
        )
    if is_valid(
        row[
            "Pct delay due to passenger handling (crowding, disabled persons, connections)"
        ]
    ):
        pct_delay[5] += int(
            row[
                "Pct delay due to passenger handling (crowding, disabled persons, connections)"
            ]
        )
    return pct_delay


def remove_empty_pct(pct_delay):
    pct_types = [
        "External causes",
        "Infrastructure",
        "Traffic management",
        "Rolling stock",
        "Station management and equipment",
        "Passenger handling",
    ]
    if pct_delay[0] == 0:
        del pct_types[0]
    if pct_delay[1] == 0:
        del pct_types[1]
    if pct_delay[2] == 0:
        del pct_types[2]
    if pct_delay[3] == 0:
        del pct_types[3]
    if pct_delay[4] == 0:
        del pct_types[4]
    if pct_delay[5] == 0:
        del pct_types[5]
    return pct_types


def get_nb_delay(row, nb_delay):
    if is_valid(row["Number of trains delayed > 15min"]):
        nb_delay[0] += int(row["Number of trains delayed > 15min"])
    if is_valid(row["Number of trains delayed > 30min"]):
        nb_delay[1] += int(row["Number of trains delayed > 30min"])
    if is_valid(row["Number of trains delayed > 60min"]):
        nb_delay[2] += int(row["Number of trains delayed > 60min"])
    return nb_delay


def print_summary(df, summary):
    avg_time, avg_nb_train, avg_nb_cancelled = st.columns(3)
    avg_time.metric("Travel time", str(int(summary[0])) + "m")
    avg_nb_train.metric("Number of trains", str(int(summary[1])))
    avg_nb_cancelled.metric("Number of cancelled trains", str(int(summary[0])))


def get_summary(df, summary, row):
    if is_valid(row["Average journey time"]):
        summary[0] += int(row["Average journey time"])
    if is_valid(row["Number of scheduled trains"]):
        summary[1] += int(row["Number of scheduled trains"])
    if is_valid(row["Number of trains delayed at departure"]):
        summary[2] += int(row["Number of trains delayed at departure"])
    return summary


def print_related_graphs(df):
    if st.session_state["dep"] == "None" or st.session_state["arr"] == "None":
        st.write("Please select 2 stations.")
        return
    if (
        st.session_state["dep"] == st.session_state["arr"]
        and st.session_state["dep"] != "Any"
    ):
        st.write("Please select 2 different stations.")
        return
    nb_entry = 0
    nb_delay = [0, 0, 0]
    pct_delay = [0, 0, 0, 0, 0, 0]
    summary = [0, 0, 0]
    categories_nb_delay = ["> 15 min", "> 30 min", "> 60 min"]
    for index, row in df.iterrows():
        if (
            row["Departure station"] == st.session_state["dep"]
            or st.session_state["dep"] == "Any"
        ) and (
            row["Arrival station"] == st.session_state["arr"]
            or st.session_state["arr"] == "Any"
        ):
            nb_entry += 1
            pct_delay = get_delay(row, pct_delay)
            nb_delay = get_nb_delay(row, nb_delay)
            summary = get_summary(df, summary, row)
    if nb_entry == 0:
        st.error("No match found.")
        return
    st.write("**Summary statistics:**")
    summary = [nb / nb_entry for nb in summary]
    print_summary(df, summary)
    pct_types = remove_empty_pct(pct_delay)
    pct_delay = [nb / nb_entry for nb in pct_delay if nb != 0]
    st.write("Average delay causes:")
    delay_fig, delay_ax = plt.subplots()
    delay_ax.pie(pct_delay, labels=pct_types, autopct="%1.1f%%")
    st.pyplot(delay_fig)
    st.write("Average delay over the years:")
    st.line_chart(
        df,
        x="Date",
        y="Average delay of late trains at departure",
        y_label="Average delay (in minutes)",
    )
    st.write("Number of trains delayed at (...) minutes:")
    nb_delay_fig, nb_delay_ax = plt.subplots()
    nb_delay_ax.bar(categories_nb_delay, nb_delay)
    nb_delay_ax.set_xlabel("Delay categories")
    nb_delay_ax.set_ylabel("Number of trains")
    st.pyplot(nb_delay_fig)


def print_unrelated_graphs(df):
    st.write("Service proportion:")
    st.bar_chart(df["Service"].value_counts(), horizontal=True)


def predict_delay(departure, arrival):
    pair_stats = st.session_state["model"]["pair_stats"]

    mask = pd.Series([True] * len(pair_stats), index=pair_stats.index)
    if departure != "Any":
        mask &= pair_stats["Departure station"] == departure
    if arrival != "Any":
        mask &= pair_stats["Arrival station"] == arrival

    row = pair_stats[mask]
    if row.empty:
        return None

    preds = st.session_state["model"]["model"].predict(
        row[st.session_state["model"]["feature_cols"]].values
    )
    return float(preds.mean())


def predictions():
    if st.session_state["dep"] == "None" or st.session_state["arr"] == "None":
        st.write("Please select 2 stations.")
        return
    if (
        st.session_state["dep"] == st.session_state["arr"]
        and st.session_state["dep"] != "Any"
    ):
        st.write("Please select 2 different stations.")
        return
    delay = predict_delay(st.session_state["dep"], st.session_state["arr"])
    if delay:
        st.write("Estimated delay:", str(round(delay)) + "m")
    else:
        st.write("Estimated delay could not be predicted.")


init()
page = st.sidebar.radio("Go to", ["Map", "Graphs", "Prediction"])
df = pd.read_csv("cleaned_dataset.csv", sep=";")
if page == "Map":
    st.subheader("Map")
    world = pd.DataFrame({"lat": [48.85], "lon": [2.75]})
    st.map(world)
elif page == "Graphs":
    st.subheader("Journey graphs")
    get_journey()
    print_related_graphs(df)
    st.subheader("Global graphs")
    print_unrelated_graphs(df)
elif page == "Prediction":
    st.subheader("Delay predictor")
    get_journey()
    predictions()
