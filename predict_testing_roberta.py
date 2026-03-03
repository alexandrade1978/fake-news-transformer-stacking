import os
import re
import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModel

ROOT = os.path.dirname(os.path.abspath(__file__))
TEST_PATH = os.path.join(ROOT, "data", "original", "testing_data.csv")
MODEL_PATH = os.path.join(ROOT, "models", "roberta_extra_feats_pt.pth")
TOKENIZER_DIR = os.path.join(ROOT, "models", "roberta_base_tokenizer")
SCALER_PATH = os.path.join(ROOT, "models", "roberta_extra_feats_scaler.joblib")
META_PATH = os.path.join(ROOT, "models", "roberta_extra_feats_meta.joblib")


def extract_features(text: str) -> dict:
    words = text.split()
    return {
        "word_count": len(words),
        "char_count": len(text),
        "avg_word_len": sum(len(w) for w in words) / len(words) if words else 0,
        "digit_count": sum(c.isdigit() for c in text),
        "special_chars": sum((not c.isalnum()) and (not c.isspace()) for c in text),
        "upper_count": sum(c.isupper() for c in text),
        "exclamation_count": text.count("!"),
        "question_count": text.count("?"),
        "url_count": len(re.findall(r"http[s]?://", text)),
    }


class RobertaWithFeatures(nn.Module):
    def __init__(self, model_name: str, num_features: int):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size = self.backbone.config.hidden_size

        self.text_dropout = nn.Dropout(0.3)
        self.feat_mlp = nn.Sequential(
            nn.BatchNorm1d(num_features),
            nn.Linear(num_features, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size + 64, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, input_ids, attention_mask, feat_input):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        cls = outputs.last_hidden_state[:, 0, :]
        cls = self.text_dropout(cls)
        feat_repr = self.feat_mlp(feat_input)
        combined = torch.cat([cls, feat_repr], dim=1)
        return self.classifier(combined).squeeze(-1)


def run() -> None:
    meta = joblib.load(META_PATH)
    model_name = meta.get("model_name", "roberta-base")
    max_len = int(meta.get("max_len", 256))
    threshold = float(meta.get("threshold", 0.5))

    try:
        test_df = pd.read_csv(TEST_PATH, sep="\t", header=None, names=["label", "text"], keep_default_na=False)
    except Exception:
        test_df = pd.read_csv(TEST_PATH, sep=",", header=None, names=["label", "text"], keep_default_na=False)

    test_df["text"] = test_df["text"].fillna("").astype(str)

    feat_df = pd.DataFrame(test_df["text"].apply(extract_features).tolist())
    scaler = joblib.load(SCALER_PATH)
    x_feats = scaler.transform(feat_df.values)
    x_feats_t = torch.tensor(x_feats, dtype=torch.float32)

    tokenizer_source = TOKENIZER_DIR if os.path.isdir(TOKENIZER_DIR) else model_name
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    enc = tokenizer(
        test_df["text"].tolist(),
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )

    x_ids = enc["input_ids"]
    x_mask = enc["attention_mask"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RobertaWithFeatures(model_name=model_name, num_features=x_feats.shape[1]).to(device)
    state = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state)
    model.eval()

    loader = DataLoader(TensorDataset(x_ids, x_mask, x_feats_t), batch_size=32, shuffle=False)

    probs = []
    with torch.no_grad():
        for ids_b, mask_b, feats_b in loader:
            logits = model(ids_b.to(device), mask_b.to(device), feats_b.to(device))
            probs.extend(torch.sigmoid(logits).cpu().numpy())

    probs = np.asarray(probs)
    preds = (probs >= threshold).astype(int)

    test_df["label"] = preds
    test_df[["label", "text"]].to_csv(TEST_PATH, sep="\t", header=False, index=False)

    print(
        json.dumps(
            {
                "rows": int(len(test_df)),
                "threshold": threshold,
                "pred_0_real": int((preds == 0).sum()),
                "pred_1_fake": int((preds == 1).sum()),
                "saved_to": TEST_PATH,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    run()
