import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Employee Salary Predictor", page_icon="💼")

TARGET = "Annual_Salary_LPA"
# Same encodings as the notebook
MAPS = {
    "Gender": {"Female": 0, "Male": 1},
    "Remote_Work": {"No": 0, "Yes": 1},
    "Job_Level": {"Junior": 1, "Mid": 2, "Senior": 3, "Lead": 4, "Manager": 5},
    "Education": {"Diploma": 0, "Bachelor": 1, "Master": 2, "PhD": 3},
    "Department": {"Operations": 0, "IT": 1, "Sales": 2, "HR": 3, "Marketing": 4},
    "City": {"Hyderabad": 0, "Mumbai": 1, "Chennai": 2, "Delhi": 3},
}


@st.cache_resource
def train_model():
    df = pd.read_csv("employee_salary_dataset.csv").drop(columns="Employee_ID")
    numeric_cols = df.select_dtypes(include="number").columns

    df["Gender"] = df["Gender"].replace({"male": "Male", "FEMALE": "Female"})
    df.loc[(df["Age"] < 18) | (df["Age"] > 70), "Age"] = float("nan")
    for col in ["Age", "Experience_Years", "Skill_Score"]:
        df[col] = df[col].fillna(df[col].median())

    # IQR outlier removal (not applied to salary)
    for col in numeric_cols.drop(TARGET):
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        df = df[df[col].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)]

    for col, mapping in MAPS.items():
        df[col] = df[col].map(mapping)

    X, y = df.drop(columns=TARGET), df[TARGET]

    # Test scores on a 20% hold-out
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pred = LinearRegression().fit(X_train, y_train).predict(X_test)
    scores = (r2_score(y_test, pred), mean_absolute_error(y_test, pred))

    # Final model on all rows, as in the notebook
    return LinearRegression().fit(X, y), X, scores


model, X, (r2, mae) = train_model()

st.title("💼 Employee Salary Predictor")
st.write("Enter the employee details to estimate annual salary in lakhs per annum (LPA).")


def number(label, col):
    low, high = int(X[col].min()), int(X[col].max())
    return st.number_input(label, low, high, int(X[col].median()))


def choice(label, col):
    return st.selectbox(label, list(MAPS[col]))


with st.form("employee"):
    left, right = st.columns(2)
    with left:
        values = {
            "Age": number("Age", "Age"),
            "Gender": choice("Gender", "Gender"),
            "Education": choice("Education", "Education"),
            "Experience_Years": number("Experience (years)", "Experience_Years"),
            "Department": choice("Department", "Department"),
            "Job_Level": choice("Job level", "Job_Level"),
            "City": choice("City", "City"),
        }
    with right:
        values.update({
            "Performance_Rating": number("Performance rating", "Performance_Rating"),
            "Certifications": number("Certifications", "Certifications"),
            "Overtime_Hours": number("Overtime hours", "Overtime_Hours"),
            "Remote_Work": choice("Remote work", "Remote_Work"),
            "Company_Tenure": number("Company tenure (years)", "Company_Tenure"),
            "Projects_Completed": number("Projects completed", "Projects_Completed"),
            "Skill_Score": number("Skill score", "Skill_Score"),
        })
    submitted = st.form_submit_button("Predict salary", type="primary")

if submitted:
    if values["Experience_Years"] > values["Age"] - 18:
        st.warning("Experience looks too high for this age, so the estimate may be unreliable.")
    row = pd.DataFrame([{k: MAPS[k][v] if k in MAPS else v for k, v in values.items()}])
    salary = model.predict(row[X.columns])[0]
    st.success(f"Estimated annual salary: ₹{max(salary, 0):.2f} LPA")

st.caption(f"Linear Regression · test R² = {r2:.3f} · average error = {mae:.2f} LPA")
