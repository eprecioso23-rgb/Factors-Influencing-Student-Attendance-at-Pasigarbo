# Pasigarbo Student Attendance Analytics (Streamlit)

A Streamlit dashboard prototype for the Capstone 1 research:

**Factors Influencing Student Attendance at Pasigarbo: A Survey-Based Predictive Analytics and Decision Support System for ADSSU**

## Repository contents

- `app.py` — interactive dashboard and Decision Tree classification demo
- `data/pasigarbo_sample_dataset.csv` — 200-row synthetic sample dataset based on the supplied Google Forms screenshots
- `requirements.txt` — Python dependencies
- `README.md` — setup and deployment instructions

## Important data notice

The included dataset is **synthetic sample data**, not actual ADSSU student responses. It is for dashboard development and testing only. Do not report its charts, distributions, feature importances, or model metrics as real research findings.

The sample includes 200 simulated rows. Among simulated attendees, the frequency distribution is:
- Almost every day: 40% (60)
- Several days: 40% (60)
- Only one day: 20% (30)

Replace `data/pasigarbo_sample_dataset.csv` with genuine, consented Google Forms responses before conducting final research analysis. Keep the same column names or update `app.py` to match the exported form columns.

## Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in this repository folder.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the dashboard:

   ```bash
   streamlit run app.py
   ```

## Deploy using Streamlit Community Cloud

1. Upload this ZIP's extracted contents to a GitHub repository.
2. Make sure `app.py`, `requirements.txt`, and the `data` folder are at the repository root.
3. Open Streamlit Community Cloud and connect your GitHub account.
4. Select the repository and branch.
5. Set the main file path to `app.py`.
6. Deploy.

## Model notes

- Target: `Attended_Most_Recent_Pasigarbo`
- Predictors: year level, college/department, and the seven Likert-scale items.
- `Attendance_Frequency` and `Main_Reason_for_Not_Attending` are intentionally excluded from predictors because they are conditional follow-up questions that reveal information about the target (target leakage).
- The current target is **reported past attendance**, not intention to attend a future Pasigarbo event.
- Model evaluation uses a stratified train/test split and reports accuracy, weighted precision, weighted recall, weighted F1-score, and a confusion matrix.
- Metrics from synthetic data are for software testing only and should not be used as research conclusions.

## Privacy

Do not commit names, email addresses, student numbers, or other identifying information to a public repository. Use anonymized, approved data and follow your institution's data privacy requirements.
