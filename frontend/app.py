
import streamlit as st
import requests

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

BACKEND_URL = "http://localhost:7860"

# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(page_title="Aurora Stays", page_icon="🏨", layout="wide")

# ---------------------------------------------------------
# Sidebar - Model parameters
# ---------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Parameters")
    k = st.slider("k (maximum chunks used)", min_value=1, max_value=10, value=6,
                  help="Maximum number of policy passages passed to the answer generator.")
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.1,
                            help="Higher values make the output more creative; lower values make it more focused.")
    max_tokens = st.slider("Max tokens", min_value=64, max_value=2048, value=512, step=64,
                           help="Maximum number of tokens in the generated answer.")

# ---------------------------------------------------------
# Main area
# ---------------------------------------------------------

st.title("🏨 Aurora Stays")
st.write("Ask a question about Aurora Stays policies. Answers come only from the hotel policy documents.")

response_type = st.radio("Response mode", ["Answer only", "Answer + Relevant Chunks"], index=1, horizontal=True)

query = st.text_input("Your question",
                      placeholder="e.g., What is the cancellation deadline for a Flexible rate booking?")

# ---------------------------------------------------------
# Submit
# ---------------------------------------------------------

if st.button("Submit", type="primary"):

    if not query.strip():
        st.warning("Please enter a question.")

    else:
        endpoint = "/v1/answer" if response_type == "Answer only" else "/v1/answer_with_relevant_chunks"
        payload = {"query": query, "k": k, "temperature": temperature, "max_tokens": max_tokens}

        try:
            with st.spinner("Searching the policies…"):
                response = requests.post(f"{BACKEND_URL}{endpoint}", json=payload, timeout=180)

            if response.status_code == 200:
                result = response.json()

                st.subheader("Answer")
                st.write(result["answer"])

                if response_type == "Answer + Relevant Chunks":
                    st.subheader("Supporting policy passages")
                    for i, chunk in enumerate(result["relevant_chunks"], start=1):
                        with st.expander(f"Passage {i}"):
                            st.write(chunk)
            else:
                st.error(f"Unable to get a response from the RAG API. Status code: {response.status_code}")

        except requests.exceptions.RequestException:
            st.error("Unable to connect to the RAG API. Please make sure the backend service is running.")
