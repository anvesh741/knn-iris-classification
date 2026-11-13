# Performance Comparison of K-Nearest Neighbors for Iris Flower Classification

Pattern Recognition course project by **Advita Gavini** and **Anvesh Kanth**.

We classify iris flowers into three species (setosa, versicolor, virginica) with the K-Nearest Neighbors (KNN) classifier, using the Iris dataset from scikit-learn. We compare different values of K and different flower measurements, and we evaluate the results with accuracy scores, confusion matrices and graphs.

## Contents

| File | Description |
|---|---|
| `KNN_Iris_Project.ipynb` | Complete project notebook for Google Colab (Steps 0–11, each explained as Why / What / How) |
| `PROJECT_GUIDE.md` | Plan, checklist, report outline, glossary and viva questions |
| `docs/index.html` | Interactive learning journey: 12 animated stations explaining the concepts from scratch |
| `Image.jpeg` | Original project proposal |

## Research questions

1. How does the number of neighbours **K** affect classification accuracy?
2. Which flower **measurements** matter most for telling the species apart?
3. Do the distance metric, neighbour weighting and feature scaling change the result?

## How to run

1. Open [Google Colab](https://colab.research.google.com) → **File → Upload notebook** → choose `KNN_Iris_Project.ipynb`
   (or open it directly from GitHub: **File → Open notebook → GitHub** and paste this repository's URL).
2. **Runtime → Run all.** All the libraries are preinstalled in Colab.

To view the learning journey, open `docs/index.html` in a browser, or enable GitHub Pages (Settings → Pages → branch `main`, folder `/docs`).

## Methods

- Stratified 80/20 train/test split (`random_state = 42`)
- Standardisation with `StandardScaler`, fitted on the training data only
- `KNeighborsClassifier`, with K chosen by 5-fold stratified cross-validation
- Experiments: K = 1–30, all 15 feature subsets, Euclidean / Manhattan / Chebyshev distance, uniform / distance weighting, with and without scaling
- Evaluation: accuracy, confusion matrix, precision / recall / F1, decision-boundary plots

## References

- Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7(2), 179–188.
- Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
