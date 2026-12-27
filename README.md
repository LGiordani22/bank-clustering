# Did the banks that failed look alike before the crisis?

Between 2007 and 2012 more than four hundred American banks failed. This project takes the balance sheets of 8,487 banks
on one day, **31 December 2006**, when almost all of them still looked healthy. An algorithm divides them into groups of
similar banks, without knowing what happened later. Only then are the failures looked up.

![How the four groups are found](outputs/animations/groups.webp)

*Every point is a bank, every ball the center of a group. First k-means is repeated with one to ten groups, and three
measures help to choose how many: up to four, two halves of the banks find the same groups. Then it is followed step by
step: every bank joins the nearest center, and every center moves to the middle of its banks. At the end, in red, the
banks that failed later, larger if they had more assets. K-means had not seen them.*

## The answer

**Yes. Three failures out of four are in one of the four groups, the banks that lent for property and construction.**

<!-- results table -->
| Group in 2006 | Banks | Failed | Failure rate | Share of all failures | Share of failed assets |
| --- | ---: | ---: | ---: | ---: | ---: |
| Farms and securities | 3,655 | 26 | 0.7% | 6% | 1.4% |
| Home loans | 1,647 | 63 | 3.8% | 14% | 65.6% |
| Property and construction | 2,932 | 338 | 11.5% | 74% | 32.8% |
| New banks | 253 | 31 | 12.3% | 7% | 0.2% |
<!-- end of the results table -->

- **It was visible in whom they lent to, much more than in the usual alarms.** At the end of 2006 the typical bank of
  that group had good profits, few bad loans and almost as much capital as the others. Only the capital ratio weighted
  by risk was lower, 11% against about 15%.
- **In dollars the picture is different.** Two thirds of the assets of the failed banks are in the home loans group, and
  almost half of the total is a single bank, Washington Mutual.
- **Inside the group, the banks that failed had twice the construction loans** of the others, 24% of their assets
  against 12%, and more brokered deposits, money bought through intermediaries that leaves quickly.
- **The groups are not a forecast.** Almost nine banks out of ten in the riskiest large group did not fail, and a simple
  rule on construction loans alone would have caught a few more failures (369 against 338).

## From thirteen characteristics to three axes

![Principal components and failures](outputs/animations/components.webp)

*The 13 characteristics, three at a time; how much each pair moves together, pink if in the same direction and light blue
if in opposite ones; the eigenvalues, that is, how much the banks differ along each new direction, against what chance
alone would give; the three largest, which become the axes; and the failures year by year, in red.*

Every bank is described by 13 numbers, which cannot be drawn. **Principal components** find the directions in which the
banks differ most: the first three hold 47% of the differences. The axes and the groups are two separate things. The
groups, which are the colors, come from k-means on all the 13 characteristics; the components, which are the axes, are
used to see them.

## A very small example

Three real banks at the end of 2006, with some of their characteristics as a share of the assets:

<!-- example table -->
| Bank | Construction | Homes | Farm | Brokered deposits | Group | Later |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Integrity Bank, Georgia | 59% | 3% | 0% | 22% | Property and construction | failed in August 2008 |
| United Bank of Iowa | 1% | 11% | 51% | 1% | Farms and securities | still open in 2012 |
| Washington Mutual | 1% | 62% | 0% | 13% | Home loans | failed in September 2008 |
<!-- end of the example table -->

The distance between two banks is the ordinary one, with thirteen coordinates instead of two: take the difference in
each characteristic, square it, add everything up and take the root. Integrity Bank is closest to the center of the
property group, United Bank of Iowa to that of the farm group, Washington Mutual to that of the home loans.

## The four groups

![Profile of the four groups](outputs/figures/profiles.png)

*Median of each group; red is above the average bank, blue below.*

The algorithm gives numbers, not names: the names were chosen afterwards, by reading this table. The new banks were
recognized without knowing when they had opened: half of them were less than a year old.

**Why four?** The loss of k-means always falls when groups are added, so it cannot choose by itself. Up to four groups,
two random halves of the banks give the same result (agreement 0.92 out of 1); with five they no longer do (0.55). Two
other measures, the gap statistic and the silhouette, prefer eight, which are reported as a finer view. The number was
fixed before looking at the failures.

**How solid are they?** The banks form one continuous cloud, not separate islands, and the borders could be drawn
elsewhere. Hierarchical clustering finds groups of the same kind, but agrees only in part (0.52).

## Method

| | |
| --- | --- |
| **Banks** | 8,783 institutions on 31 December 2006; 296 are left out, such as branches of foreign banks and institutions that hardly lend |
| **Characteristics** | The FDIC offers 2,378 fields: 30 are asked for, 14 characteristics are built and 13 used, because costs repeat what profit says |
| **Preparation** | Values beyond the lowest and highest 1% are brought back to those limits; then every characteristic has mean 0 and variance 1 |
| **Groups** | K-means (Lloyd, 1982) on all the characteristics together, best of 50 starts |
| **How many** | Gap statistic, silhouette and stability between random halves, against data without groups |
| **Components** | Eigenvectors of the correlation matrix; five are more than chance (parallel analysis), the fifth only just |
| **Outcome** | Failures from 2007 to 2012. Banks rescued with public help or merged with others do not count as failed |

The characteristics were chosen knowing how the crisis went. The danger of too many construction loans was not a secret,
however: the supervisors published guidelines about it in December 2006.

The [guide](guide/guide.pdf) explains every step from the beginning, starting from how to read the balance sheet of a
bank. The [notebook](notebooks/results.ipynb) walks through the results. The two animations are also pages that can be
turned with the mouse and moved with the arrow keys, [groups](outputs/animations/groups.html) and
[components](outputs/animations/components.html): download them and open them in a browser.

## Reproduce

Python 3.12 or later. From the root of the repository:

```
python -m venv .venv
.venv\Scripts\activate            # source .venv/bin/activate on macOS and Linux
pip install -r requirements.txt
pip install -e .
python scripts/download_data.py
python run_all.py
pytest
```

`download_data.py` receives a few megabytes from the FDIC, without registration. `run_all.py` rebuilds every table and
figure in a few minutes, and `python run_all.py --only outcomes` runs a single block.
`python scripts/record_animations.py` records the two animations, and needs Chrome or Edge. The guide is compiled with
`latexmk -pdf guide.tex` in `guide/`.

`requirements.txt` pins the packages used directly, `requirements-lock.txt` all of them. The stored outputs were
produced on Windows with Python 3.14; on other systems the font of the figures may differ. The FDIC sometimes corrects
old balance sheets, so data downloaded later may differ slightly.

## Contents

```
src/         the bank_clustering package
tests/       tests of the data, the groups, the components and the pages
outputs/     tables (CSV), figures (PDF and PNG) and animations
notebooks/   walk through the results
guide/       the guide, in LaTeX and PDF
scripts/     download of the data and recording of the animations
run_all.py   the whole pipeline
```

## Data

Balance sheets, failures and mergers come from the [BankFind](https://api.fdic.gov/banks/docs/) service of the Federal
Deposit Insurance Corporation (FDIC), the US agency that insures bank deposits. The repository does not contain the
original files, only the results computed from them, for research and teaching. The FDIC has no part in this project.

## References

- Arthur, D. and Vassilvitskii, S. (2007). k-means++: The Advantages of Careful Seeding. *Proceedings of the Eighteenth
  Annual ACM-SIAM Symposium on Discrete Algorithms*.
- Buja, A. and Eyuboglu, N. (1992). Remarks on Parallel Analysis. *Multivariate Behavioral Research*.
- Cole, R. A. and White, L. J. (2012). Déjà Vu All Over Again: The Causes of U.S. Commercial Bank Failures This Time
  Around. *Journal of Financial Services Research*.
- Federal Deposit Insurance Corporation (2017).
  [Crisis and Response: An FDIC History, 2008–2013](https://www.fdic.gov/publications/crisis-and-response-fdic-history-2008-2013).
- Glorfeld, L. W. (1995). An Improvement on Horn's Parallel Analysis Methodology for Selecting the Correct Number of
  Factors to Retain. *Educational and Psychological Measurement*.
- Horn, J. L. (1965). A Rationale and Test for the Number of Factors in Factor Analysis. *Psychometrika*.
- Hotelling, H. (1933). Analysis of a Complex of Statistical Variables into Principal Components. *Journal of
  Educational Psychology*.
- Hubert, L. and Arabie, P. (1985). Comparing Partitions. *Journal of Classification*.
- Lange, T., Roth, V., Braun, M. L. and Buhmann, J. M. (2004). Stability-Based Validation of Clustering Solutions.
  *Neural Computation*.
- Lloyd, S. P. (1982). Least Squares Quantization in PCM. *IEEE Transactions on Information Theory*.
- Pearson, K. (1901). On Lines and Planes of Closest Fit to Systems of Points in Space. *Philosophical Magazine*.
- Rousseeuw, P. J. (1987). Silhouettes: A Graphical Aid to the Interpretation and Validation of Cluster Analysis.
  *Journal of Computational and Applied Mathematics*.
- Tibshirani, R., Walther, G. and Hastie, T. (2001). Estimating the Number of Clusters in a Data Set via the Gap
  Statistic. *Journal of the Royal Statistical Society: Series B*.
- Ward, J. H. (1963). Hierarchical Grouping to Optimize an Objective Function. *Journal of the American Statistical
  Association*.

## License

The code is released under the [MIT license](LICENSE). The data belong to their source.
