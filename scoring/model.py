"""Load the résumé–job classifier and score (résumé, job) pairs exactly as the model card does."""
import numpy as np
import torch
import transformers
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

transformers.logging.set_verbosity_error()


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(cfg, device=None):
    device = device or get_device()
    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    model = AutoModelForSequenceClassification.from_pretrained(cfg["model_id"]).to(device).eval()
    return tok, model, device


def fit_score(logits, model):
    """s(x) = logit_GoodFit - logit_NoFit (plan §4.1). Looks labels up by name, never by position."""
    l2i = model.config.label2id
    return logits[..., l2i["Good Fit"]] - logits[..., l2i["No Fit"]]


@torch.no_grad()
def score_pairs(resumes, jobs, tok, model, device, max_length=512, batch_size=32, desc="scoring"):
    """Return logits as an (N, 3) numpy array. Tokenization matches the model card:
    tok(resume, job, truncation=True, max_length=512)."""
    out = []
    for i in tqdm(range(0, len(resumes), batch_size), desc=desc):
        enc = tok(resumes[i:i + batch_size], jobs[i:i + batch_size], truncation=True,
                  max_length=max_length, padding=True, return_tensors="pt").to(device)
        out.append(model(**enc).logits.float().cpu())
    return torch.cat(out).numpy().astype(np.float64)
