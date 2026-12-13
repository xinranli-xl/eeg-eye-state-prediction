# EEG Eye State Prediction

> Can EEG signals predict whether a person's eyes are open or closed, and which EEG channels contribute most to that prediction?

Final project for INFO 1998 (Cornell University, Fall 2026). The full analysis (exploratory data analysis, modeling, evaluation, interpretation and reflection) is in one notebook: [`EEG_Eye_State.ipynb`](EEG_Eye_State.ipynb).

## Summary

Random Forest was the best of the three classifiers I tested, but its performance was modest: **52.3% accuracy and 0.40 macro F1 on the held-out test set**. The EEG signals appear to carry some information about eye state, but not enough for reliable prediction in this setup. A large shift in the eye-state distribution over the recording made the chronological evaluation especially hard, and it is a central finding of the project.

## Research question and hypothesis

- **Question:** Can EEG signals predict whether a person's eyes are open or closed, and which channels contribute most?
- **Hypothesis:** EEG signals contain patterns associated with eye state, so machine learning models should beat a simple baseline. Some channels may contribute more than others.

## Data

- **Source:** [EEG Eye State dataset](https://doi.org/10.24432/C57G7J), UCI Machine Learning Repository (Roesler, 2013).
- **Content:** one continuous EEG recording from a single person with a 14-channel headset, 14,980 observations.
- **Label:** `0` = eyes open, `1` = eyes closed.

## Approach

1. **Exploratory data analysis:** class distribution, EEG signals over the first 500 observations, and correlations between channels.
2. **Chronological split (70% / 15% / 15%):** training = 10,486 rows, validation = 2,247, test = 2,247. I split by time instead of randomly because the data is one continuous recording. A random split would put near-identical neighboring samples in both training and test sets and give overly optimistic results.
3. **Models:**
   - Majority-class baseline
   - Logistic Regression and K-Nearest Neighbors (k = 5) on standardized features (scaler fit on the training set only)
   - Random Forest (100 trees, `random_state=42`)
4. **Evaluation:** accuracy, macro precision / recall / F1, and confusion matrices on both validation and test sets. Random Forest feature importance for channel ranking.

## Results

| Model | Val. accuracy | Val. macro F1 | Test accuracy | Test macro F1 |
|---|---|---|---|---|
| Majority-class baseline | 43.44% | 0.303 | 8.14% | 0.075 |
| Logistic Regression | 42.50% | 0.298 | 24.12% | 0.235 |
| K-Nearest Neighbors | 49.09% | 0.485 | 45.35% | 0.362 |
| **Random Forest** | **50.78%** | **0.495** | **52.34%** | **0.404** |

On the test set, Random Forest reached a recall of 0.53 for eyes open and 0.47 for eyes closed. Its precision for eyes closed was only 0.08, so most "eyes closed" predictions were wrong.

## Key findings

- **Some signal, but not reliable.** Random Forest and KNN beat the baseline on the validation set (Logistic Regression did not), but no model classified both eye states well.
- **Temporal distribution shift.** Eyes closed made up 53.06% of the training data, 43.44% of the validation data and only 8.14% of the test data. Models trained on the early part of the recording faced a very different class balance later on.
- **Accuracy can mislead.** The baseline always predicts "closed", so its test accuracy equals the share of closed samples (8.14%). Macro F1 and per-class metrics give a fairer picture.
- **Channel importance.** In the Random Forest, **P7** (0.123) ranked highest, followed by **O1**, **F8** and **F7**. This shows which channels the model relied on, not which channels are physiologically more important or causally related to eye state.

## Limitations

- Only one person was recorded, so the results cannot be assumed to generalize to other people.
- The recording is short, and the changing class balance makes it hard to tell whether the models struggled to learn EEG patterns or to adapt to changing conditions.
- Models were used with basic settings and no hyperparameter tuning or signal processing.
- Feature importance is a description of model behavior, not evidence of causal or neurological mechanisms.

Further work would need recordings from multiple people and conditions, more robust temporal validation, and possibly more advanced signal-processing methods.

## How to run

**In Google Colab:** open [colab.research.google.com](https://colab.research.google.com), choose *File → Open notebook → GitHub*, paste this repository's URL and select `EEG_Eye_State.ipynb`. Then run all cells.

**Locally:**

```bash
pip install pandas numpy matplotlib seaborn scikit-learn ucimlrepo
jupyter notebook EEG_Eye_State.ipynb
```

The dataset is downloaded automatically with the `ucimlrepo` package (dataset id 264), so an internet connection is required.

## Repository contents

```
├── EEG_Eye_State.ipynb   # full analysis, figures and written interpretation
└── README.md
```

## Citation

Roesler, O. (2013). *EEG Eye State* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C57G7J

## Author

Xinran Li, Cornell University.
