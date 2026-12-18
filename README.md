# Can a model spot phishing on an unfamiliar domain?

Dhruti Ray · CSCI 4465 Machine Learning · Fall 2026

The project measures how many phishing links a detector catches while keeping validation false alarms at or below 1% of legitimate links. The main test keeps entire domains out of training. A random-URL test measures what changes when a domain can appear on both sides.

## Start here

| File | Contents |
| --- | --- |
| Dhruti_Ray_Z00425017_Phishing_Detection_Report.pdf | Seven-section course report with results, uncertainty, limitations and references |
| Dhruti_Ray_Z00425017_Phishing_Detection.pptx | Exam-week slides with a speaking script in each slide’s notes |
| Phishing_Detection.ipynb | Executed notebook with tables, plots, confusion counts and a local screening example |
| study.py | Model fitting, threshold selection, evaluation, bootstrap and error analysis |
| study_data.py | Archive checks, URL parsing, Public Suffix List grouping and split assignment |
| study_figures.py | Figures regenerated from the saved measurements |
| screen_urls.py | Local CSV screener using the selected URL-only model |
| data/ | Original UCI archive, frozen suffix list and attribution |
| model/url_screen.joblib | Fitted URL-only model, feature order and validation threshold |
| results/ | Measured tables, sample decisions, split assignments and figures |

## Run the study

Use Python 3.12. From the extracted Final_Project folder create a virtual environment and activate it.

```sh
python -m venv .venv
```

On Windows PowerShell, run `.\.venv\Scripts\Activate.ps1`. On macOS or Linux, run `source .venv/bin/activate`. Then run:

```sh
python -m pip install -r requirements.txt
python study.py
```

The two source data files are already in the ZIP. The study reads the CSV directly from its original archive. It checks SHA-256 values, rebuilds both split designs from seed 42 and writes the results into this folder. Final-fit time measures fitting only and varies by machine. The original run used Python 3.12.14 on Linux x86-64 with two computation threads during fitting and one during the bootstrap.

To view the completed notebook, open it in a notebook viewer. To run its cells again in VS Code or Jupyter, choose the project’s Python environment and use **Run All**. The notebook imports the same study modules as the command line. To execute the entire file without a notebook editor:

```sh
python -m ipykernel install --user --name phiusiil-study
jupyter execute --kernel_name=phiusiil-study --inplace Phishing_Detection.ipynb
```

## Try the local screener

```sh
python screen_urls.py demo/addresses.csv results/demo_decisions.csv
```

Supply a local CSV with a column named `URL` and a distinct output path. The screener reads absolute HTTP and HTTPS addresses as text. Each output is `review`, `no alert` or `invalid input`. The demo includes reserved example addresses and a malformed input to illustrate the three output states. These examples carry no ground-truth labels. The model never opens a website. Its decisions support manual review.

## Read the outputs

| Output under results/ | How to read it |
| --- | --- |
| audit.json, cohorts.csv | Raw and cleaned counts, class counts, unique domains and overlap with training |
| split_assignments.csv.gz | One row per retained URL. Source row is the one-based data record in the original CSV, excluding the header. The integer domain ID is a zero-based rank of the sorted group keys. |
| training_quartiles.csv | Training-only quartiles by class for all 15 measured inputs |
| tuning.csv, selected_models.csv | Three training folds per candidate setting, fold fit times, partial ROC areas and selected model families |
| metrics.csv | Validation/test confusion counts, thresholds, precision, recall, actual FPR, accuracy, F1, average precision and final-fit times |
| intervals.csv, contrasts.csv | Point estimates and percentile bounds from 1,000 whole-domain bootstrap draws. Multiply metric differences by 100 for percentage points. |
| error_slices.csv, decision_changes.csv | Within-test domain repetition, training familiarity, and paired URL versus page decisions |
| model_comparison.png, split_contrasts.png | Held-out performance and recall differences between the split designs |
| demo_decisions.csv | Output of the notebook’s offline example |

Phishing is the positive class in all project outputs. UCI’s raw CSV uses the opposite coding. A missing precision means that no alerts were raised. A slice with zero eligible cases has undefined rates. Precision, recall, FPR, F1, accuracy and average precision are stored as fractions. In metrics.csv the fixed blocklist uses a binary match score. The learned thresholds apply to scikit-learn decision scores. Fit time is repeated on the validation and test rows for the same fitted model.

In the grouped test, the URL-only trees missed 95 phishing links and flagged 164 legitimate ones. The point estimates measure this source and sample. The archive lacks capture dates, domain age and campaign identities. The report explains what those gaps mean for use on new traffic.
