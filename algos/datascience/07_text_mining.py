# title: Text Mining: TF-IDF, Topics & Sentiment
# family: NLP
# level: Intermediate
# summary: Turn raw text into numbers, classify it, and discover its hidden topics.
# idea: Bag-of-words counts word occurrences; TF-IDF down-weights words that appear everywhere. A linear classifier on TF-IDF is a strong text baseline. Latent Dirichlet Allocation (or NMF) discovers topics as groups of words that co-occur.
# pros: Fast, interpretable baselines | Works with little data
# cons: Ignores word order and context
# tags: TF-IDF, bag of words, LDA, NMF, sentiment
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

pos = [
    "great movie loved the acting",
    "wonderful plot and brilliant cast",
    "an excellent heartfelt film",
    "fantastic story really enjoyable",
    "loved it brilliant and moving",
    "superb direction wonderful performance",
    "a delight great fun",
    "beautiful and clever excellent",
]
neg = [
    "terrible movie hated the acting",
    "boring plot and awful cast",
    "a dull lifeless film",
    "dreadful story really tedious",
    "hated it awful and slow",
    "poor direction terrible performance",
    "a bore no fun",
    "ugly and stupid dreadful",
]
sci = [
    "the telescope observed a distant galaxy",
    "planets orbit the star in space",
    "astronomers study black holes and galaxies",
    "the rocket launched into orbit around earth",
]
cook = [
    "add flour and sugar then bake the cake",
    "chop onions and fry in olive oil",
    "simmer the soup with garlic and herbs",
    "whisk eggs and bake in the oven",
]
docs, y = pos + neg, [1] * len(pos) + [0] * len(neg)
pipe = make_pipeline(TfidfVectorizer(), LogisticRegression(C=20)).fit(docs, y)
print(
    "CV accuracy (sentiment):",
    cross_val_score(make_pipeline(TfidfVectorizer(), LogisticRegression(C=20)), docs, y, cv=4)
    .mean()
    .round(2),
)
for t in ["a brilliant wonderful movie", "an awful boring film"]:
    print(f"{t!r:34} -> P(positive) = {pipe.predict_proba([t])[0, 1]:.2f}")

vec = pipe.named_steps["tfidfvectorizer"]
coef = pipe.named_steps["logisticregression"].coef_[0]
names = np.array(vec.get_feature_names_out())
order = np.argsort(coef)
cv = CountVectorizer(stop_words="english")
Xc = cv.fit_transform(sci + cook)
lda = LatentDirichletAllocation(2, random_state=0, max_iter=60).fit(Xc)
vocab = np.array(cv.get_feature_names_out())
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
idx = np.r_[order[:8], order[-8:]]
ax[0].barh(names[idx], coef[idx], color=["#ea4335"] * 8 + ["#34a853"] * 8)
ax[0].set_title("Words driving sentiment")
for t, a in zip(range(2), ax[1:]):
    top = lda.components_[t].argsort()[-8:]
    a.barh(vocab[top], lda.components_[t][top], color=["#1a73e8", "#fbbc04"][t])
    a.set_title(f"Discovered topic {t + 1}")
plt.tight_layout()
plt.show()
