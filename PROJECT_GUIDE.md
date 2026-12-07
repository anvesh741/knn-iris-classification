# Project Guide: KNN for Iris Flower Classification

**Team:** Advita Gavini & Anvesh Kanth · **Course:** Pattern Recognition

This guide takes you from zero knowledge to a finished project, with a notebook, a report and a presentation. Use it together with:

| File | What it is | When to use it |
|---|---|---|
| **Learning Journey** (interactive web page) | 12 animated stations that teach every concept from scratch | **First.** Do a station before the matching notebook step |
| `KNN_Iris_Project.ipynb` | The full project code for Google Colab, with Why / What / How at every step | Run it step by step |
| `PROJECT_GUIDE.md` (this file) | The plan, checklist, report template, glossary and viva questions | Keep it open the whole time |

---

## 1. The project in one paragraph

We teach a computer to recognise which of 3 iris species a flower belongs to, using only 4 measurements of its petals and sepals. We use the **K-Nearest Neighbours (KNN)** method: *"a new flower is probably the same species as the flowers it most resembles."* We then run experiments to answer three questions. **How many neighbours (K) should we ask? Which measurements matter most? Do other settings (distance type, weighting, scaling) matter?** We judge the answers using **accuracy, confusion matrices and graphs**.

**What makes our project different:** two **research extensions** based on recent papers.
- **RQ4: KNN-Shapley data valuation** (Jia et al. 2019; Yang et al. 2024). We deliberately mislabel some training flowers and test whether KNN can find its own bad data.
- **RQ5: Conformal prediction.** KNN outputs a *set* of species with a **guaranteed** 90% chance of containing the truth, so it can say "versicolor or virginica, not sure" instead of guessing.

## 2. The big picture: why this project teaches pattern recognition

Every pattern-recognition system, from face unlock and spam filters to medical diagnosis, follows the same pipeline. Our project contains every stage:

```
 Real world  →  Measure  →  Features  →  Prepare  →  Learn  →  Predict  →  Evaluate  →  Improve
 (flowers)     (ruler)     (4 numbers)  (split,     (KNN     (vote of    (accuracy,    (tune K,
                                         scale)      stores    K nearest)  confusion     choose
                                                     examples)             matrix)       features)
```

When you understand this project, you understand the skeleton of all of machine learning.

---

## 3. Step-by-step plan (3 weeks)

Tick the boxes as you go. Each notebook step maps to a Learning Journey station.

### Week 1: Learn the basics and meet the data
- [ ] **Learning Journey stations 1–6** (pattern → ML → iris → features → feature space → distance). Take the quiz at the end of each one.
- [ ] Set up Colab (see section 4).
- [ ] Run **notebook Step 0** (setup) and **Step 1** (load data). Fill in the 📝 cell.
- [ ] Run **Step 2** (EDA). Study the pair plot together and write down your prediction for the best feature.

### Week 2: Build and experiment
- [ ] **Learning Journey stations 7–10** (KNN algorithm → choosing K → scaling → train/test split).
- [ ] Run **Steps 3–5** (split, scale, baseline). Play with `new_flower` values.
- [ ] Run **Step 6: Experiment A (vary K)** → answers RQ1.
- [ ] Run **Step 7: Experiment B (vary features)** → answers RQ2.
- [ ] Run **Step 8: Experiment C (bonus)** → answers RQ3.
- [ ] Save every figure (right-click → *Save image as*) into a `figures/` folder for the report.

### Week 3: Evaluate, write, present
- [ ] **Learning Journey stations 11–12** (measuring performance, the full pipeline).
- [ ] Run **Steps 9–10** (confusion matrix, decision boundaries).
- [ ] 🔬 Run **Step 11: KNN-Shapley data valuation** → answers RQ4. Also try `K_VAL = 1`.
- [ ] 🔬 Run **Step 12: Conformal prediction** → answers RQ5.
- [ ] 🧪 Run **Steps 13–17** (statistics, NCA, classifier comparison, other datasets, robustness) → answers RQ6–RQ9. The whole notebook runs in about 1–2 minutes.
- [ ] 🎮 Try the **Step 18** demo sliders. Use it live in the presentation.
- [ ] Run **Step 19** (both summary tables) and read the conclusions together.
- [ ] Read the abstracts of the research papers in section 6 (references 5–11). You must be able to explain them in your own words.
- [ ] Write the report using the template in section 6.
- [ ] Build slides (≈10 slides, see section 7).
- [ ] Rehearse with the viva questions in section 9: quiz each other.

### Suggested split of work (you both must understand everything!)
| Advita leads | Anvesh leads | Together |
|---|---|---|
| EDA (Step 2), Experiment B (features) | Experiments A (K) and C (metrics), decision boundaries | Learning Journey, conclusions, slides, viva practice |
| Report: Introduction, Dataset, Results B | Report: Method, Results A & C | Report: Abstract, Discussion, Conclusion |
| 🔬 Step 11: KNN-Shapley (RQ4) | 🔬 Step 12: Conformal prediction (RQ5) | Related-work section (both papers' ideas) |
| 🔬 Steps 14–15: NCA and classifier comparison (RQ7–RQ8) | 🧪 Steps 13, 16–17: statistics, other datasets, robustness (RQ6, RQ9) | 🎮 Step 18 demo for the presentation |

---

## 4. Working in Google Colab

1. Go to **https://colab.research.google.com** and sign in with a Google account.
2. **File → Upload notebook** → choose `KNN_Iris_Project.ipynb`.
   *(Or put the file in Google Drive → right-click → Open with → Google Colaboratory.)*
3. **File → Save a copy in Drive**, so your work is saved to your own Drive.
4. To share with your partner: **Share** button (top right) → add their email as *Editor*.
5. Run one cell with **Shift + Enter**, or everything with **Runtime → Run all**.
6. If something breaks: **Runtime → Restart session**, then run again from the top. Cells depend on earlier cells, so always run in order.
7. Text cells: double-click to edit, Shift + Enter to finish.

**Common beginner errors**
| Error | Meaning | Fix |
|---|---|---|
| `NameError: name 'df' is not defined` | You skipped an earlier cell | Run all the cells above it |
| `ModuleNotFoundError` | A library is missing (rare on Colab) | `!pip install <name>` in a new cell |
| The output looks different from your partner's | Different random split | Make sure `RANDOM_STATE = 42` is unchanged |

---

## 5. Core concepts, short version (details are in the Learning Journey)

1. **Pattern recognition**: finding regularities in data and using them to make decisions about new data.
2. **Supervised learning**: learning from examples where the right answer (label) is known.
3. **Classification**: predicting a *category* (setosa / versicolor / virginica), not a number.
4. **Feature**: one measurable property (petal length). **Feature vector**: all of a sample's features together, e.g. `[5.1, 3.5, 1.4, 0.2]`.
5. **Feature space**: each flower is a point; similar flowers are close together.
6. **Distance**: how we measure "similar". Euclidean = straight line; Manhattan = city blocks.
7. **KNN**: find the K closest training flowers → majority vote.
8. **Choosing K**: small K overfits (noisy, jagged); large K underfits (too smooth). Odd K avoids ties between 2 classes.
9. **Scaling**: put features on the same ruler so that no feature dominates the distance.
10. **Train/test split**: hold data back to test honestly on unseen flowers.
11. **Cross-validation**: rotate the test part k times and average the scores, which is more reliable.
12. **Accuracy, confusion matrix, precision, recall, F1**: how we measure success and see the mistakes.
13. **Data valuation (KNN-Shapley)**: a fair score for how much each training example helps (positive) or hurts (negative) the model. For KNN it can be computed exactly and fast.
14. **Conformal prediction**: instead of one answer, output a *set* of classes that contains the truth with a guaranteed probability (e.g. 90%).

### Research extensions explained simply
**KNN-Shapley.** Imagine the training flowers are a team, and the team's "score" is how many validation flowers KNN gets right. The Shapley value asks: *on average, how much does the score change when this flower joins the team?* A correctly labelled flower among its own species helps (positive value). A mislabelled flower sits among the other species and casts wrong votes (negative value). Jia et al. (2019) found a formula that computes this exactly for KNN after just sorting by distance. Yang et al. (2024) showed the values are "inflated" (some harmful flowers still look positive), so we **rank** the values instead of using 0 as a cut-off.

**Conformal prediction.** Take a set of flowers the model never trained on (the *calibration* set). For each one, measure how "surprised" the model is by the true species (the *nonconformity score*). Find the score that 90% of calibration flowers stay below: that's the threshold q̂. For a new flower, include every species whose score is below q̂. Because new flowers behave like calibration flowers, the true species lands in the set at least 90% of the time. Easy flowers get 1 species and borderline flowers get 2.

---

## 6. Report template (copy this structure)

**Title:** Performance Comparison of K-Nearest Neighbors for Iris Flower Classification

1. **Abstract** (≈150 words): the problem, the method (KNN, scikit-learn, Colab), what you varied (K, features, metrics), the key numbers (best K, best accuracy, best features) and the one-sentence conclusion.
2. **Introduction**: what pattern recognition is and why classification matters (real-world examples). Why KNN (simple, intuitive, no training phase). Your five research questions (RQ1–3 from the proposal plus the RQ4–5 research extensions).
   - **2.1 Related work** (≈½ page): KNN (Cover & Hart 1967). Data valuation with Shapley values for KNN (Jia et al. 2019) and its recent extensions and critiques (weighted KNN-Shapley, Wang et al. 2024; inflation, Yang et al. 2024). Conformal prediction (Angelopoulos & Bates 2021), neighbour-based conformal prediction (Ghosh et al. 2023), and the finding that KNN works best with the margin nonconformity score (2021 workshop study). End with: *"We are the first in our class to test these ideas on Iris."*
3. **Dataset**: the Iris dataset (Fisher, 1936), with 150 samples, 4 features, 3 balanced classes. Include a feature table and *Figure 1: pair plot*. Observations: setosa is separable, while versicolor and virginica overlap.
4. **Methodology**
   - 4.1 The KNN algorithm (steps + Euclidean distance formula)
   - 4.2 Pre-processing: stratified 80/20 split, standardisation (fit on training data only)
   - 4.3 Evaluation: accuracy, 5-fold stratified CV, confusion matrix, precision / recall / F1
   - 4.4 Experimental design: Exp. A (K = 1–30), Exp. B (15 feature subsets), Exp. C (metric × weighting × scaling)
   - 4.5 KNN-Shapley data valuation: the formula, the 90/30 valuation split, 10 simulated label errors, 30 repeated trials
   - 4.6 Split conformal prediction: LAC vs margin scores, 90/30/30 train/calibration/test split, 200 repeated splits, α = 0.05–0.30
5. **Results**
   - 5.1 Exp. A: *Figure 2: accuracy vs K* plus the best K
   - 5.2 Exp. B: *Figure 3: feature-subset bar chart* plus a table
   - 5.3 Exp. C: a table of metric × weighting × scaling
   - 5.4 Final model: *Figure 4: confusion matrices* plus the classification report
   - 5.5 *Figure 5: decision boundaries for different K*
   - 5.6 RQ4: *Figure 6: (a) detection curve, (b) cleaning curve, (c) value map*, plus the 30-trial detection rate and inflation rate
   - 5.7 RQ5: *Table: coverage and set size per score and α*, *Figure 7: coverage vs target*, *Figure 8: prediction-set map with the "not sure" zone*
6. **Discussion**: why petal features dominate; why versicolor and virginica get confused (they overlap in feature space); overfitting vs underfitting seen in Figures 2 and 5; why scaling matters little *here* (same units) but a lot in general. Did your results confirm the papers (KNN-Shapley finds noisy labels; inflation exists; margin beats LAC for KNN; coverage guarantee holds)? Discuss limitations.
7. **Conclusion & future work**
8. **References**
   - Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7(2), 179–188.
   - Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Trans. Information Theory*, 13(1), 21–27.
   - Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
   - Duda, R. O., Hart, P. E., & Stork, D. G. (2001). *Pattern Classification* (2nd ed.). Wiley.
   - Jia, R. et al. (2019). Efficient Task-Specific Data Valuation for Nearest Neighbor Algorithms. *PVLDB* 12(11). https://arxiv.org/abs/1908.08619
   - Wang, J. T., Mittal, P., & Jia, R. (2024). Efficient Data Shapley for Weighted Nearest Neighbor Algorithms. https://arxiv.org/abs/2401.11103
   - Yang et al. (2024). On the Inflation of KNN-Shapley Value. https://arxiv.org/abs/2405.17489
   - Angelopoulos, A. N., & Bates, S. (2021). A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. https://arxiv.org/abs/2107.07511
   - Ghosh, S. et al. (2023). Improving Uncertainty Quantification of Deep Classifiers via Neighborhood Conformal Prediction. *AAAI 2023*. https://arxiv.org/abs/2303.10694
   - How Nonconformity Functions and Difficulty of Datasets Impact the Efficiency of Conformal Classifiers (2021). https://arxiv.org/abs/2108.05677

   ⚠️ Read at least the abstract of each paper yourselves before citing it. Do not quote numbers from a paper you have not opened.

---

## 7. Presentation outline (≈10 slides)
1. Title + team
2. What is pattern recognition? (everyday examples)
3. The Iris dataset (flower picture + feature table)
4. EDA: the pair plot (setosa separates easily, the other two overlap)
5. How KNN works (a diagram: new point, K circle, vote)
6. Method: split → scale → KNN → cross-validation
7. Exp. A: accuracy vs K (plus the decision-boundary images)
8. Exp. B: which features matter
9. Final confusion matrix + Exp. C table
10. 🔬 Research extension 1: "KNN finds its own bad data" (detection curve)
11. 🔬 Research extension 2: "KNN that says *I'm not sure*" (prediction-set map + coverage plot)
12. Conclusions, limitations, future work → Q&A

---

## 8. Glossary

| Term | Plain meaning |
|---|---|
| **Algorithm** | A step-by-step recipe a computer follows |
| **Accuracy** | Correct predictions ÷ all predictions |
| **Bias (underfitting)** | The model is too simple and misses the real pattern |
| **Class / Label / Target** | The answer we want to predict (the species) |
| **Classifier** | A model that assigns categories |
| **Confusion matrix** | A table of true class vs predicted class |
| **Cross-validation (k-fold)** | Split into k parts, test on each part in turn, then average |
| **Data leakage** | Test information sneaking into training, which inflates scores falsely |
| **DataFrame** | A table in pandas |
| **Decision boundary** | The line where the prediction switches from one class to another |
| **Euclidean distance** | Straight-line distance: √(Σ(differences²)) |
| **Manhattan distance** | City-block distance: Σ\|differences\| |
| **EDA** | Exploratory Data Analysis: looking at the data before modelling |
| **Feature** | One measured property of a sample |
| **Feature space** | An imaginary space where each feature is one axis |
| **Feature selection** | Choosing which features to use |
| **Feature vector** | The list of a sample's feature values |
| **F1-score** | The harmonic mean of precision and recall |
| **Generalisation** | Performing well on new, unseen data |
| **Hyperparameter** | A setting chosen by us, not learned (e.g. K) |
| **KNN** | K-Nearest Neighbours: classify by majority vote of the K closest examples |
| **Lazy learner** | Does no work at training time and computes at prediction time (KNN) |
| **Model** | The trained thing that makes predictions |
| **Overfitting (variance)** | Memorising noise: great on the training data, worse on new data |
| **Pipeline** | A chain of steps (scale → KNN) treated as one model |
| **Precision** | Of the flowers predicted as X, the fraction that really are X |
| **Recall** | Of the flowers that really are X, the fraction we found |
| **random_state** | A seed that makes "random" results repeatable |
| **Sample / Instance** | One data point (one flower) |
| **Standardisation (z-score)** | (value − mean) ÷ std, giving each feature mean 0 and std 1 |
| **Stratify** | Keep the class proportions equal across the splits |
| **Supervised learning** | Learning from labelled examples |
| **Test set** | Data held back for the final, honest evaluation |
| **Training set** | Data the model learns from |
| **Calibration set** | Held-out data used only to set the conformal threshold q̂ |
| **Conformal prediction** | A method that outputs a set of classes containing the truth with a guaranteed probability |
| **Coverage** | How often the prediction set contains the true class |
| **Data valuation** | Measuring how much each training example contributes to the model |
| **Exchangeability** | The assumption that data points come in random order (needed for the conformal guarantee) |
| **Label noise** | Training examples with the wrong label |
| **Nonconformity score** | How "strange" a label looks for an input; a high score means unlikely |
| **Prediction set** | The list of classes conformal prediction outputs, e.g. {versicolor, virginica} |
| **Shapley value** | A game-theory fair share of credit; here, how much one training flower helps or hurts |
| **Validation set** | Data held out from training to measure or tune something (not the final test set) |

---

## 9. Likely viva / presentation questions (with model answers)

1. **Why KNN?** It is the most intuitive classifier, with no complex maths in training. It makes the core idea of pattern recognition visible (similar inputs → similar outputs) and works very well on small, clean, low-dimensional data like Iris.
2. **What does K mean, and how did you choose it?** It is the number of neighbours that vote. We chose it by 5-fold cross-validation on the training set (the K with the highest mean CV accuracy), not by peeking at the test set.
3. **Why not just choose the K with the best test accuracy?** Then the test set is used for tuning and is no longer an unbiased estimate. That would be a form of data leakage.
4. **Why is training accuracy 100% at K = 1?** Every training flower is its own nearest neighbour (distance 0), so it always "predicts" itself correctly. That is memorisation, not learning.
5. **Why use an odd K?** With 2 competing classes an odd K can't tie. With 3 classes ties are still possible, and scikit-learn breaks them by the class order.
6. **Why scale the features?** KNN uses distances, so features with larger ranges would dominate. Scaling gives every feature an equal say.
7. **Why fit the scaler only on the training data?** The test set must stay unseen. Using its mean and std would leak information.
8. **Which features were most important, and why?** The petal length and width. The petals differ a lot between species, while the sepals overlap, especially sepal width.
9. **Which species get confused?** Versicolor and virginica, because their measurements overlap in feature space. Setosa is perfectly separable.
10. **What is a confusion matrix?** A table where row = true class and column = predicted class. The diagonal holds the correct predictions and the off-diagonal cells show which mistakes happen.
11. **Precision vs recall?** Precision: when we say X, how often are we right? Recall: of all the real X, how many did we catch?
12. **What are KNN's weaknesses?** It is slow at prediction on big data (it compares against every example), sensitive to scaling and irrelevant features, struggles in very high dimensions (the "curse of dimensionality") and must store the whole dataset.
13. **What is cross-validation, and why use it?** Rotate which part of the data is the test set, then average. It makes better use of a small dataset and gives a more stable estimate.
14. **Euclidean vs Manhattan?** Euclidean is the straight-line distance (it squares the differences, so large gaps count more). Manhattan is the sum of absolute differences (more robust to a single large difference).
15. **What would you do next?** Implement calibrated KNN-Shapley (Yang et al. 2024), weighted KNN-Shapley (Wang et al. 2024) and class-conditional conformal prediction, then compare KNN with other classifiers.
16. **What is a Shapley value, in one sentence?** The average amount a training example adds to the model's validation accuracy, taken over all possible orders in which the examples could be added.
17. **Why is KNN-Shapley special?** Normally Shapley values need an exponential number of subsets. For KNN, Jia et al. (2019) proved an exact recursive formula after sorting the training points by distance, which takes milliseconds.
18. **What is the "inflation" problem?** Yang et al. (2024) showed that KNN-Shapley values are biased upwards, so some harmful points still get positive values. That's why we rank by value instead of trusting the sign. We measured how often it happened.
19. **What does conformal prediction guarantee, and what does it assume?** The prediction set contains the true class with probability ≥ 1 − α, on average. It assumes only that calibration and test data are exchangeable (in random order). It makes no assumption about the model being correct.
20. **Why can a set like {versicolor, virginica} be better than one answer?** It is honest: when a flower sits in the overlap region, the model admits it. A forced single answer would be wrong about 1 time in 3 there, without warning.
21. **Margin vs LAC score?** LAC = 1 − p(y). Margin = best rival's share − p(y). Margin also looks at the competition, and the 2021 study found it most efficient for KNN. We checked which gave smaller sets on Iris.
22. **Why did you split the training set again (90/30) for these steps?** Valuation and calibration need data the model did not train on. The test set must stay locked for the final evaluation.
