# Valleri Social

**Creator intelligence for brands.**

Understand the audience and the creator on a deeper level.

Valleri Social is an AI-assisted creator intelligence platform designed to help brands evaluate influencers beyond subscriber counts and surface-level engagement metrics.

It combines creator discovery, audience analysis, creator overlap analysis and a custom-trained neural sentiment engine.

## The problem

Brands often evaluate creators using follower counts, average views and engagement rates alone.

These metrics do not fully explain how audiences respond to creators or how audiences overlap across channels.

Valleri Social brings these signals together to support more informed creator selection.

## How it works

1. **Creator discovery** — Identify and qualify creators using channel and engagement metrics.
2. **Content intelligence** — Collect recent uploads and video metadata.
3. **Audience collection** — Retrieve available public comments for analysis.
4. **Audience analysis** — Examine audience activity and creator overlap.
5. **Sentiment inference** — Classify comments using a custom-trained neural network.
6. **Client delivery** — Use the resulting intelligence to support creator recommendations.

## Business model

Valleri Social operates as a managed creator intelligence service.

Brands contact Valleri Social, communicate their campaign requirements and receive creator recommendations informed by the internal analysis pipeline.

The website serves as the public-facing storefront. The Python intelligence engine operates separately as an internal processing system.

## Creator intelligence pipeline

The initial discovery and content archive included 50 qualified creators and 500 archived uploads.

The modular pipeline includes:

- YouTube creator discovery and qualification.
- Video and Shorts metadata collection.
- Public comment collection.
- Audience activity analysis.
- Creator audience overlap analysis.
- Neural sentiment classification.

## Valleri Sentiment Engine V2

A custom neural network implemented using NumPy for binary comment sentiment classification.

### Architecture

- Tokenization and vocabulary-based encoding.
- Maximum sequence length of 64 tokens.
- 64-dimensional token embeddings.
- Mean pooling.
- 128-unit hidden layer with ReLU activation.
- Two-class softmax output.

The model predicts positive or negative sentiment. Neutral sentiment is not currently a separate output class.

### Training and evaluation

| Metric | Result |
|---|---:|
| Training comments | 526,059 |
| Validation comments | 67,753 |
| Held-out test comments | 67,887 |
| Test accuracy | 83.87% |
| Test macro F1 | 0.8386 |
| Majority-class baseline | 50.64% |

### Per-class performance

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Negative | 81.42% | 87.22% | 0.8422 |
| Positive | 86.61% | 80.60% | 0.8350 |

Results are from the held-out evaluation dataset. Performance may vary across languages, creator categories and real-world comments.

## Repository structure

    .
    ├── index.html
    ├── dashboard.html
    ├── transition.js
    ├── fonts/
    └── creator-intelligence/
        ├── requirements.txt
        ├── .env.example
        ├── pipeline/
        │   ├── discovery.py
        │   ├── content_archiver.py
        │   ├── comments_scraper.py
        │   ├── audience_analyzer.py
        │   └── creator_overlap.py
        └── sentiment/
            ├── model_v2.py
            ├── predict_v2.py
            ├── encode_v2.py
            ├── train_v2.py
            ├── evaluate_v2.py
            ├── best_model_v2.npz
            └── vocab_v2.json

## Local setup

Install the Python dependencies:

    pip install -r creator-intelligence/requirements.txt

### Run sentiment inference

    python creator-intelligence/sentiment/predict_v2.py \
    "This creator makes excellent videos."

The inference script loads the included model weights and vocabulary locally. No external API key is required for sentiment prediction.

### Creator collection

For creator discovery and collection, copy the environment template:

    cp creator-intelligence/.env.example creator-intelligence/.env

Add your own YouTube Data API credentials to the local .env file.

Private datasets, API credentials and raw comments are not included in this repository.

Training and evaluation scripts require separately prepared datasets. The included weights and vocabulary are sufficient for inference.

## Technology stack

- Python
- NumPy
- YouTube Data API
- HTML
- CSS
- JavaScript

## Project status

Valleri Social is a hackathon-stage creator intelligence product with a deployed storefront, a modular creator research pipeline and a trained sentiment classification model.

Future development includes richer audience segmentation, multilingual sentiment analysis and more advanced creator-brand matching.
