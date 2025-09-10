import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Bayesian Playground", layout="centered")

def bayes(prior, sensitivity, specificity):
    false_alarm = 1 - specificity
    posterior = (sensitivity * prior) / ((sensitivity * prior) + (false_alarm * (1 - prior)))
    return posterior

st.title("Bayesian Probability — Interactive Playground")
st.markdown('''
This interactive app demonstrates Bayesian updates using sliders and simulations.
Use the controls below to change priors, test sensitivity/specificity, and watch how the
posterior probability responds. There are also pages for **sequential updating** and **simulations**.
''')

page = st.sidebar.selectbox("Choose view", ["Single Update", "Sequential Updating", "Simulation & Confusion Matrix", "About / Download"]) 

if page == "Single Update":
    st.header("Single Bayesian Update (Medical Test Example)")
    st.write("Adjust the prevalence (prior), test sensitivity and specificity, then see the posterior probability given a *positive* test result.")

    col1, col2 = st.columns(2)

    with col1:
        prior = st.slider("Disease prevalence (Prior)", min_value=0.000, max_value=1.000, value=0.01, step=0.001, format="%.3f")
        sensitivity = st.slider("Sensitivity (P(Test+ | Disease))", min_value=0.50, max_value=1.00, value=0.95, step=0.01)
        specificity = st.slider("Specificity (P(Test- | No disease))", min_value=0.50, max_value=1.00, value=0.90, step=0.01)

    with col2:
        posterior = bayes(prior, sensitivity, specificity)
        st.metric("Posterior P(Disease | Test+)", f"{posterior:.4f}")
        st.write("Interpretation: given a positive test, this is the probability the person actually has the disease.")
        st.markdown("**Bayes formula used:**")
        st.latex(r"P(D|+) = \frac{P(+|D)\,P(D)}{P(+|D)\,P(D) + P(+|\neg D)\,P(\neg D)}")

    st.subheader("Prior vs Posterior")
    fig, ax = plt.subplots(figsize=(5,3))
    ax.bar(["Prior", "Posterior"], [prior, posterior])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability")
    ax.set_title("Prior vs Posterior")
    st.pyplot(fig)

    st.markdown("Try increasing sensitivity and specificity, or raise prevalence — notice how the posterior changes.")

elif page == "Sequential Updating":
    st.header("Sequential Bayesian Updating (Repeated Evidence)")
    st.write("Start with a prior and repeatedly incorporate identical independent pieces of evidence (e.g., repeated positive test results).")
    prior = st.slider("Initial prior", min_value=0.001, max_value=0.999, value=0.10, step=0.001, format="%.3f")
    sensitivity = st.slider("Evidence likelihood if true (Sensitivity)", 0.50, 1.00, 0.9)
    specificity = st.slider("Evidence likelihood if false (Specificity)", 0.50, 1.00, 0.9)

    steps = st.number_input("Number of evidence steps", min_value=1, max_value=200, value=20, step=1)

    posteriors = []
    p = prior
    false_alarm = 1 - specificity
    for i in range(steps):
        p = (sensitivity * p) / ((sensitivity * p) + (false_alarm * (1 - p)))
        posteriors.append(p)

    df = pd.DataFrame({"Step": np.arange(1, steps+1), "Posterior": posteriors})

    st.line_chart(df.set_index("Step"))

    st.write("Final posterior after", steps, "pieces of identical evidence:", f"{posteriors[-1]:.6f}")

    st.markdown("You can think of each step as observing another *positive* test result; the posterior becomes the new prior for the next update.")

elif page == "Simulation & Confusion Matrix":
    st.header("Simulation: Tests on a Population")
    n = st.number_input("Population size", min_value=100, max_value=200000, value=10000, step=100)
    prevalence = st.slider("True prevalence (P(D))", 0.000, 1.000, 0.01, step=0.001, format="%.3f")
    sensitivity = st.slider("Sensitivity", 0.50, 1.00, 0.95)
    specificity = st.slider("Specificity", 0.50, 1.00, 0.90)

    # Simulate population
    rng = np.random.default_rng(42)
    true_disease = rng.random(n) < prevalence
    # Test results
    test_pos = np.zeros(n, dtype=bool)
    # If disease -> positive with probability sensitivity
    test_pos[true_disease] = rng.random(np.sum(true_disease)) < sensitivity
    # If no disease -> false positive with probability (1 - specificity)
    test_pos[~true_disease] = rng.random(np.sum(~true_disease)) < (1 - specificity)

    tp = np.sum(true_disease & test_pos)
    fp = np.sum(~true_disease & test_pos)
    fn = np.sum(true_disease & ~test_pos)
    tn = np.sum(~true_disease & ~test_pos)

    st.subheader("Confusion Matrix (counts)")
    cm = pd.DataFrame({
        "Test+": [int(tp), int(fp)],
        "Test-": [int(fn), int(tn)]
    }, index=["Disease", "No Disease"])
    st.table(cm)

    st.markdown("**From simulation:**")
    st.write(f"Positive tests: {int(tp+fp)} ({(tp+fp)/n:.2%} of population)")
    if tp + fp > 0:
        st.write(f"Empirical P(Disease | Test+) = {tp/(tp+fp):.4f} (if at least one positive occurred)")
    else:
        st.write("No positives in simulation; try increasing population or prevalence.")

    st.subheader("Visualize outcomes")
    fig2, ax2 = plt.subplots(figsize=(5,3))
    vals = [tp, fp, fn, tn]
    labels = ["TP", "FP", "FN", "TN"]
    ax2.bar(labels, vals)
    ax2.set_title("Counts by Outcome")
    st.pyplot(fig2)

    st.markdown("This simulation helps bridge intuition: even with a high-sensitivity test, when prevalence is low, many positive results can be false positives.")

else:
    st.header("About this app & Download")
    st.markdown('''
**What this app contains**
- Interactive sliders to explore Bayes' theorem.
- Sequential updating to see how belief evolves with repeated evidence.
- Population simulation to connect probabilities with raw counts and confusion matrices.

**How to run locally**
1. Save the file `bayesian_streamlit_app.py`.
2. Install dependencies (recommended):
```
pip install streamlit numpy pandas matplotlib
```
3. Run:
```
streamlit run bayesian_streamlit_app.py
```

''')
    with open(__file__, 'r') as fh:
        code_txt = fh.read()
    st.download_button("Download app file", data=code_txt, file_name="bayesian_streamlit_app.py", mime="text/x-python")
