# Amazon Phone Review Sentiment

**Can a ready-made tool tell happy customers from unhappy ones?**

This started as a university course project that labelled phone reviews with TextBlob. I later came back to it and asked the question the first version skipped: are those labels right? I checked them against the star ratings, then tested other methods on the same reviews.

**What I found:** the original version missed 4 out of 5 unhappy customers. A simple model trained on the reviews finds 85% of them.

![Accuracy and negative reviews found, for each method](charts/method_comparison.png)

## Results

Tested on 721 different reviews. Star ratings are the answer key: 1 to 2 stars is Negative, 3 is Neutral, 4 to 5 is Positive.

| Method | Labelled correctly | Negative reviews found | Macro F1 |
|---|---|---|---|
| Always answer "Positive" | 61.6% | 0% | 0.25 |
| TextBlob, original version | 55.6% | 19.2% | 0.43 |
| TextBlob, narrower Neutral range | 67.0% | 39.3% | 0.51 |
| VADER | 72.1% | 58.0% | 0.54 |
| **Trained model** | **82.4%** | **85.3%** | **0.62** |

Macro F1 gives Negative, Neutral and Positive equal weight. 1.00 is perfect.

## Why TextBlob struggles

TextBlob scores words such as "good" and "bad". Unhappy customers often just describe the problem, so it finds nothing to score:

| Review | Stars | TextBlob | Trained model |
|---|---|---|---|
| "Stopped working for no reason and nobody could repair the phone." | 1 | Neutral | Negative |
| "bought this unlocked phone, worked fine for a week, and just died" | 1 | Positive | Negative |
| "Phone freezes constantly. WILL BE RETURNING!" | 1 | Neutral | Positive (also wrong) |

![TextBlob labels by star rating](charts/textblob_by_stars.png)

The original version also used a wide Neutral range (scores from -0.2 to 0.2). Narrowing it helps, but not enough.

## Where each method goes wrong

![Mistakes made by each method](charts/mistakes.png)

No method handles 3-star reviews well. They often mix praise and complaints, and there are only 53 of them to learn from.

## From course project to now

| | Course project | Improved version |
|---|---|---|
| Methods | TextBlob | TextBlob, VADER and a trained model |
| Checked against star ratings | Average rating per label only | Accuracy, reviews found per label, macro F1 |
| Repeated reviews | Counted more than once | Removed |
| Code | [`original/amazon-sentiment-analysis.py`](original/amazon-sentiment-analysis.py), kept unchanged | [`compare_methods.py`](compare_methods.py) |

## How the test works

1. Load the 1,095 rows and remove repeats (same wording and same stars). 721 remain.
2. Label every review with each method.
3. Compare each label with the star rating.

The trained model is logistic regression on word and word-pair counts (TF-IDF). It is tested with 5-fold cross-validation, so each review is labelled by a model that never saw it in training. Reviews with the same wording stay in the same fold.

## Run it

Tested with Python 3.12.

```
pip install -r requirements.txt
python compare_methods.py
```

This prints the scores, then writes the charts to `charts/` and the numbers to `results/scores.csv`.

To run the course version: `python original/amazon-sentiment-analysis.py`

## Limits

- All reviews are for one phone, the Samsung Galaxy S4. The results may not hold for other products.
- The trained model learned from this phone's reviews. TextBlob and VADER did not, so they start at a disadvantage.
- Some reviews are in Spanish, and TextBlob and VADER are used here with their English word lists.
- Star ratings are not a perfect answer key. Some people write a kind review and still give 1 star.

## Data

`data.xlsx` is a small part of the public Kaggle dataset [Amazon Reviews: Unlocked Mobile Phones](https://www.kaggle.com/datasets/PromptCloudHQ/amazon-reviews-unlocked-mobile-phones) by PromptCloud, listed there as CC0 (public domain). The full dataset has 413,840 reviews. This file has all 1,095 rows for one listing: "Samsung Galaxy S4 i9505 16GB LTE Unlocked International Version White".

I compared the two files row by row. 1,078 rows match exactly. The other 17 differ only in accents and symbols that were damaged when the Excel file was made.
