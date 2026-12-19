import streamlit as st
import pandas as pd
import pickle

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="DeliveryAI | Delay Prediction",
    page_icon="🚚",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_artifact():
    with open("delivery_delay_model.pkl", "rb") as file:
        return pickle.load(file)

artifact = load_artifact()

model = artifact["model"]
preprocessor = artifact["preprocessor"]
feature_columns = artifact["feature_columns"]

# ---------------- GET TRAINING CATEGORIES ----------------
categorical_cols = list(
    preprocessor.transformers_[1][2]
)

encoder = (
    preprocessor.named_transformers_["cat"]
    .named_steps["encoder"]
)

category_options = dict(
    zip(categorical_cols, encoder.categories_)
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background-color: #0E1117;
    color: #FAFAFA;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    padding: 30px;
    border-radius: 18px;
    background: linear-gradient(135deg, #142850, #27496D);
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
}

.hero p {
    color: #D6E4F0;
    font-size: 17px;
}

div.stButton > button {
    width: 100%;
    height: 55px;
    background: #2563EB;
    color: white;
    border-radius: 12px;
    border: none;
    font-size: 18px;
    font-weight: bold;
}

div.stButton > button:hover {
    background: #1D4ED8;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
    <h1>🚚 DeliveryAI</h1>
    <p>Smart E-Commerce Delivery Delay Prediction System</p>
    <p>Powered by Machine Learning | Random Forest Classifier</p>
</div>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("DeliveryAI")
st.sidebar.write("ML Prediction Dashboard")

st.sidebar.markdown("---")
st.sidebar.info(
    "Enter order, warehouse, transportation "
    "and delivery conditions to predict "
    "the delivery delay risk."
)

st.sidebar.markdown("---")
st.sidebar.caption("Model: Random Forest")
st.sidebar.caption("Task: Binary Classification")

# ---------------- INPUT FORM ----------------
st.subheader("📦 Delivery Information")
st.write("Enter the delivery details below.")

user_input = {}

with st.form("delivery_form"):

    col1, col2, col3 = st.columns(3)

    numeric_transformer = (
        preprocessor.named_transformers_["num"]
    )

    numeric_imputer = (
        numeric_transformer.named_steps["imputer"]
    )

    numeric_cols = list(
        preprocessor.transformers_[0][2]
    )

    numeric_defaults = dict(
        zip(numeric_cols, numeric_imputer.statistics_)
    )

    for i, feature in enumerate(feature_columns):

        column = [col1, col2, col3][i % 3]

        with column:

            if feature in category_options:

                options = category_options[feature].tolist()

                user_input[feature] = st.selectbox(
                    feature.replace("_", " "),
                    options
                )

            elif feature == "Public_Holiday":

                user_input[feature] = st.selectbox(
                    "Public Holiday",
                    [0, 1],
                    format_func=lambda x: (
                        "Yes" if x == 1 else "No"
                    )
                )

            else:

                default_value = float(
                    numeric_defaults.get(feature, 0)
                )

                user_input[feature] = st.number_input(
                    feature.replace("_", " "),
                    min_value=0.0,
                    value=default_value,
                    step=1.0
                )

    st.markdown("---")

    submitted = st.form_submit_button(
        "🚀 Predict Delivery Status"
    )

# ---------------- PREDICTION ----------------
if submitted:

    input_df = pd.DataFrame(
        [user_input],
        columns=feature_columns
    )

    processed_input = preprocessor.transform(
        input_df
    )

    prediction = model.predict(
        processed_input
    )[0]

    probabilities = model.predict_proba(
        processed_input
    )[0]

    class_labels = model.classes_.tolist()

    delayed_probability = probabilities[
        class_labels.index(1)
    ]

    st.markdown("---")

    st.subheader("📊 Prediction Result")

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        if prediction == 1:

            st.error("⚠️ Delivery is predicted to be DELAYED")

            st.write(
                "The model predicts that this order "
                "may experience a delivery delay."
            )

        else:

            st.success("✅ Delivery is predicted to be ON TIME")

            st.write(
                "The model predicts that this order "
                "is unlikely to experience a delay."
            )

    with result_col2:

        st.metric(
            "Estimated Delay Probability",
            f"{delayed_probability * 100:.2f}%"
        )

        st.progress(
            float(delayed_probability)
        )

        st.caption(
            "Model-estimated probability, not a guarantee."
        )

    st.markdown("---")

    st.subheader("📋 Submitted Delivery Details")

    st.dataframe(
        pd.DataFrame([user_input]),
        use_container_width=True
    )

# ---------------- FOOTER ----------------
st.markdown("---")

st.caption(
    "DeliveryAI | Machine Learning Project | "
    "Random Forest Delivery Delay Prediction"
)