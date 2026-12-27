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

## Valleri Sentiment Engine V3

A custom-trained convolutional neural network (CNN) for binary
sentiment classification of social media comments, implemented
in NumPy.

### Architecture

- Vocabulary of 30,000 tokens.
- Maximum sequence length of 64 tokens.
- 64-dimensional token embeddings.
- Convolution kernels of sizes 2, 3 and 4.
- 32 filters per kernel.
- Global max pooling.
- 64-unit hidden layer with ReLU activation.
- Two-class softmax output: negative and positive.

### Training methodology

The CNN was pretrained on labelled tweet data and fine-tuned
on a YouTube comments sentiment dataset. The YouTube data was
deduplicated and split by video ID into training, validation
and test partitions.

### Model performance

| Model | Held-out test accuracy |
|---|---:|
| V2 — Mean-pooling neural network | 83.87% |
| V3 — Convolutional neural network | 85.23% |

V3 improves accuracy by 1.36 percentage points on the original
held-out YouTube dataset.

### Human-labelled pilot evaluation

A separate pilot annotation exercise evaluated 100 comments
from the original test partition. Of these, 55 received
unambiguous positive or negative human labels.

| Metric | Result |
|---|---:|
| V3 binary accuracy | 81.82% (45/55) |
| Original label agreement with human labels | 83.64% (46/55) |
| Negative recall | 100% (11/11) |
| Positive recall | 77.27% (34/44) |

The remaining 45 comments were labelled neutral (42), mixed
(1) or unclear (2). V3 does not support these categories as
separate outputs.

This small, single-annotator pilot is diagnostic, not a
definitive measure of real-world performance.

### Limitations

- Binary classification only; no neutral or mixed class.
- Softmax scores are not necessarily calibrated probabilities.
- Performance may vary across languages, topics and sarcasm.
- Dataset labels may contain noise.
- The model is intended as one signal in creator analysis,
  not a standalone measure of creator quality.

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
            ├── model_v3.py
            ├── predict_v3.py
            ├── best_model_v3.npz
            └── vocab_v3.json

## Local setup

Install the Python dependencies:

    pip install -r creator-intelligence/requirements.txt

### Run sentiment inference

    python creator-intelligence/sentiment/predict_v3.py \
    "This creator makes excellent videos."

The inference script loads the included model weights and vocabulary locally. No external API key is required for sentiment prediction.

### Creator collection

For creator discovery and collection, copy the environment template:

    cp creator-intelligence/.env.example creator-intelligence/.env

Add your own YouTube Data API credentials to the local .env file.

Private datasets, API credentials and raw comments are not included in this repository.

The included V3 weights and vocabulary are sufficient for local inference. Private training datasets are not included.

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
