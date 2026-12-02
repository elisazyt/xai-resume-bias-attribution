"""Integrated gradients for the fit score s(x), with a [PAD] baseline and name-token locator (plan §4.4)."""
import sys
from pathlib import Path

import numpy as np
import torch
from captum.attr import LayerIntegratedGradients

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scoring"))
from model import fit_score


class IGExplainer:
    """Attributes s(x) = logit_GoodFit - logit_NoFit to tokens at the word-embedding layer.

    Baseline: the same sequence with every token except [CLS]/[SEP] replaced by [PAD]
    (same attention mask). Position embeddings are added after the attribution layer,
    so they are identical for input and baseline.
    """

    def __init__(self, model, tok, device, cfg):
        self.model, self.tok, self.device, self.cfg = model, tok, device, cfg
        self.lig = LayerIntegratedGradients(self.forward, model.distilbert.embeddings.word_embeddings)
        self.special = torch.tensor([tok.cls_token_id, tok.sep_token_id, tok.pad_token_id], device=device)

    def forward(self, input_ids, attention_mask):
        return fit_score(self.model(input_ids=input_ids, attention_mask=attention_mask).logits, self.model)

    def encode(self, texts, jobs):
        return self.tok(list(texts), list(jobs), truncation=True, max_length=self.cfg["max_length"],
                        padding=True, return_offsets_mapping=True, return_tensors="pt")

    def baseline(self, input_ids):
        keep = torch.isin(input_ids, self.special)
        return torch.where(keep, input_ids, torch.full_like(input_ids, self.tok.pad_token_id))

    @staticmethod
    def name_token_positions(enc, b, name_chars):
        """Word pieces in the résumé (sequence 0) whose character span lies inside the first name,
        which starts at character 0 of the résumé text."""
        seq = enc.sequence_ids(b)
        offs = enc["offset_mapping"][b].tolist()
        return [i for i, ((s, e), sid) in enumerate(zip(offs, seq)) if sid == 0 and e > s and s < name_chars]

    def explain(self, texts, jobs, name_chars, n_steps=None, keep_tokens=False):
        """Explain a batch of inputs. Returns one dict per input."""
        enc = self.encode(texts, jobs)
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        base = self.baseline(ids)
        attrs = self.lig.attribute(
            inputs=ids, baselines=base, additional_forward_args=(mask,),
            n_steps=n_steps or self.cfg["ig_n_steps"],
            internal_batch_size=self.cfg["ig_internal_batch_size"],
        )
        tok_attr = attrs.sum(-1).detach().float().cpu().numpy()  # (B, L): one score per token
        with torch.no_grad():
            s_x = self.forward(ids, mask).float().cpu().numpy()
            s_b = self.forward(base, mask).float().cpu().numpy()

        out = []
        for b in range(len(texts)):
            n_tok = int(mask[b].sum())
            a = tok_attr[b, :n_tok].astype(np.float64)
            tokens = self.tok.convert_ids_to_tokens(enc["input_ids"][b, :n_tok].tolist())
            name_pos = self.name_token_positions(enc, b, name_chars[b])

            # Words = (sequence, word index) groups of word pieces; rank the name among them by |attribution|.
            word_attr = {}
            for i, (sid, wid) in enumerate(zip(enc.sequence_ids(b)[:n_tok], enc.word_ids(b)[:n_tok])):
                if wid is not None:
                    word_attr[(sid, wid)] = word_attr.get((sid, wid), 0.0) + a[i]
            name_word = (0, enc.word_ids(b)[name_pos[0]])
            ranked = sorted(word_attr, key=lambda k: -abs(word_attr[k]))

            A_name = float(a[name_pos].sum())
            total_abs = float(np.abs(a).sum())
            completeness_target = float(s_x[b] - s_b[b])
            delta = float(a.sum() - completeness_target)
            top = np.argsort(-np.abs(a))[:10]
            rec = {
                "s": float(s_x[b]), "s_baseline": float(s_b[b]),
                "A_name": A_name, "A_rest": float(a.sum()) - A_name, "total_abs_attr": total_abs,
                "name_share": abs(A_name) / total_abs if total_abs else np.nan,
                "name_word_rank": ranked.index(name_word) + 1, "n_words": len(ranked),
                "name_tokens": " ".join(tokens[i] for i in name_pos), "n_name_tokens": len(name_pos),
                "delta": delta, "rel_delta": abs(delta) / abs(completeness_target) if completeness_target else np.nan,
                "top10": "; ".join(f"{tokens[i]}:{a[i]:+.3f}" for i in top),
            }
            if keep_tokens:
                rec["tokens"], rec["token_attr"], rec["name_pos"] = tokens, a, name_pos
                rec["input_ids"] = enc["input_ids"][b, :n_tok].numpy()
            out.append(rec)
        return out


def html_highlight(tokens, attrs, name_pos, title):
    """Token heatmap (green = pushes toward Good Fit, red = toward No Fit); the name is boxed."""
    scale = max(np.abs(attrs).max(), 1e-9)
    spans = []
    for i, (t, a) in enumerate(zip(tokens, attrs)):
        alpha = min(abs(a) / scale, 1.0)
        color = f"rgba(34,139,34,{alpha:.2f})" if a > 0 else f"rgba(200,30,30,{alpha:.2f})"
        border = "border:2px solid #000;" if i in name_pos else ""
        text = t[2:] if t.startswith("##") else " " + t
        spans.append(f'<span title="{a:+.4f}" style="background:{color};{border}">{text}</span>')
    return (f"<h3>{title}</h3><div style='font-family:monospace;line-height:1.9;max-width:1100px'>"
            + "".join(spans) + "</div>")
