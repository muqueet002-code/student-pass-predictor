
import pandas as pd
from sklearn.linear_model import LogisticRegression
import streamlit as st

st.title("Will this student pass?")

@st.cache_resource
def load_model():
    students = pd.read_csv("students.csv")

    X = students[
        ["hours_studied", "attendance", "prev_marks"]
    ]

    y = students["passed"]

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    return model

model = load_model()

hours = st.slider("Hours studied", 0.0, 10.0, 5.0)
attendance = st.slider("Attendance", 40, 100, 75)
marks = st.slider("Previous marks", 0, 100, 60)

if st.button("Predict"):
    one = pd.DataFrame(
        [[hours, attendance, marks]],
        columns=["hours_studied", "attendance", "prev_marks"]
    )

    chance = model.predict_proba(one)[0][1]

    if chance >= 0.5:
        st.success(f"Pass - {chance:.1%} confidence")
    else:
        st.error(f"Fail - {chance:.1%} confidence")
