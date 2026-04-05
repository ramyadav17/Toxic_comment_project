# ============================================================
# app.py — Toxic Comment Classifier UI
# ============================================================

import streamlit as st
import numpy as np
import pickle
import re
import torch
import torch.nn as nn
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, Bidirectional, LSTM,
    GlobalMaxPooling1D, Dense, Dropout,
    Conv1D, Concatenate
)
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import BertModel, BertTokenizer

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Toxic Comment Classifier",
    page_icon="🛡️",
    layout="wide"
)

# ── Constants ─────────────────────────────────────────────────
LABEL_COLS   = ['toxic', 'severe_toxic', 'obscene',
                'threat', 'insult', 'identity_hate']
LABEL_COLORS = {
    'toxic':          '#E24B4A',
    'severe_toxic':   '#A32D2D',
    'obscene':        '#D85A30',
    'threat':         '#BA7517',
    'insult':         '#534AB7',
    'identity_hate':  '#993556',
}
LABEL_ICONS = {
    'toxic':          '',
    'severe_toxic':   '',
    'obscene':        '',
    'threat':         '',
    'insult':         '',
    'identity_hate':  '',
}
MAX_VOCAB    = 30000
MAX_LEN      = 200
MAX_LEN_BERT = 128
EMBED_DIM    = 100
THRESHOLD    = 0.5

EXAMPLE_COMMENTS = {
    "Clean comment": 
        "Thank you for the helpful explanation, I really learned a lot from this article.",
    "Mildly toxic": 
        "This is such a stupid idea, why would anyone think this is a good approach?",
    "Toxic + insulting": 
        "You are a complete idiot and nobody wants to hear your pathetic opinions.",
    "Threat": 
        "Keep talking like that and you will regret it. I know where you live.",
    "Obscene": 
        "What the hell is wrong with you people, this is absolute garbage content.",
    "Identity hate": 
        "People like you don't deserve to be on this platform. Go back to where you came from.",
}


# ── Model definitions (must match training code exactly) ──────
def build_bilstm(embedding_matrix):
    inp = Input(shape=(MAX_LEN,))
    x   = Embedding(MAX_VOCAB, EMBED_DIM,
                    weights=[embedding_matrix], trainable=False)(inp)
    x   = Bidirectional(LSTM(128, return_sequences=True))(x)
    x   = Dropout(0.3)(x)
    x   = GlobalMaxPooling1D()(x)
    x   = Dense(64, activation='relu')(x)
    x   = Dropout(0.2)(x)
    out = Dense(6, activation='sigmoid')(x)
    model = Model(inputs=inp, outputs=out)
    return model

def build_cnn(embedding_matrix):
    inp     = Input(shape=(MAX_LEN,))
    x       = Embedding(MAX_VOCAB, EMBED_DIM,
                        weights=[embedding_matrix], trainable=False)(inp)
    branches = []
    for fs in [2, 3, 4]:
        c = Conv1D(128, fs, activation='relu', padding='valid')(x)
        p = GlobalMaxPooling1D()(c)
        branches.append(p)
    merged  = Concatenate()(branches)
    z       = Dense(128, activation='relu')(merged)
    z       = Dropout(0.3)(z)
    out     = Dense(6, activation='sigmoid')(z)
    model   = Model(inputs=inp, outputs=out)
    return model

class BertToxicClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert    = BertModel.from_pretrained('bert-base-uncased')
        self.dropout = nn.Dropout(0.3)
        self.linear  = nn.Linear(768, 6)

    def forward(self, input_ids, attention_mask):
        out    = self.bert(input_ids=input_ids,
                           attention_mask=attention_mask)
        pooled = self.dropout(out.pooler_output)
        return self.linear(pooled)


# ── Load all models (cached so they only load once) ───────────
@st.cache_resource
def load_all_models():
    # tokenizer
    with open('data/processed/tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)

    # embedding matrix
    emb_mat = np.load('data/processed/embedding_matrix.npy')

    # BiLSTM
    bilstm = build_bilstm(emb_mat)
    bilstm.load_weights('models/bilstm_best.keras')

    # CNN
    cnn = build_cnn(emb_mat)
    cnn.load_weights('models/cnn_best.keras')

    # BERT
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bert_model = BertToxicClassifier()
    bert_model.load_state_dict(
        torch.load('models/bert_best.pt', map_location=device)
    )
    bert_model.eval()
    bert_model.to(device)
    bert_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

    return tokenizer, emb_mat, bilstm, cnn, bert_model, bert_tokenizer, device


# ── Preprocessing ─────────────────────────────────────────────
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'[^a-z0-9\s!?.,]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def predict_bilstm_cnn(model, text, tokenizer):
    cleaned = clean_text(text)
    seq     = tokenizer.texts_to_sequences([cleaned])
    padded  = pad_sequences(seq, maxlen=MAX_LEN,
                            padding='post', truncating='post')
    probs   = model.predict(padded, verbose=0)[0]
    return probs

def predict_bert(model, tokenizer, text, device):
    enc = tokenizer(
        text,
        max_length=MAX_LEN_BERT,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    ids   = enc['input_ids'].to(device)
    masks = enc['attention_mask'].to(device)
    with torch.no_grad():
        logits = model(ids, masks)
        probs  = torch.sigmoid(logits).cpu().numpy()[0]
    return probs

# ── Confidence bar renderer ───────────────────────────────────
def render_confidence_bars(probs, model_name, col):
    with col:
        st.markdown(f"#### {model_name}")
        any_toxic = any(p >= THRESHOLD for p in probs)
        if any_toxic:
            st.error(" Toxic content detected")
        else:
            st.success(" Clean comment")

        st.markdown("---")
        for label, prob in zip(LABEL_COLS, probs):
            icon     = LABEL_ICONS[label]
            color    = LABEL_COLORS[label]
            pct      = round(float(prob) * 100, 1)
            flagged  = prob >= THRESHOLD

            label_display = label.replace('_', ' ').title()

            # bar fill using HTML progress bar
            bar_html = f"""
            <div style="margin-bottom:10px;">
              <div style="display:flex; justify-content:space-between;
                          margin-bottom:3px;">
                <span style="font-size:13px; font-weight:{'600' if flagged else '400'};
                             color:{'#E24B4A' if flagged else 'inherit'};">
                  {icon} {label_display}
                </span>
                <span style="font-size:13px; font-weight:600;
                             color:{'#E24B4A' if flagged else 'inherit'};">
                  {pct}%
                </span>
              </div>
              <div style="background:#e0e0e0; border-radius:6px; height:10px;">
                <div style="width:{pct}%; background:{color};
                            border-radius:6px; height:10px;
                            opacity:{'1.0' if flagged else '0.5'};">
                </div>
              </div>
            </div>
            """
            st.markdown(bar_html, unsafe_allow_html=True)


# ── Main app ──────────────────────────────────────────────────
def main():

    # Header
    st.markdown("""
        <h1 style='text-align:center; margin-bottom:0;'>
            🛡️ Toxic Comment Classifier
        </h1>
        <p style='text-align:center; color:gray; margin-top:4px;'>
            Comparing BiLSTM · CNN · BERT on the Jigsaw dataset
        </p>
        <hr/>
    """, unsafe_allow_html=True)

    # Load models
    with st.spinner("Loading models... (first run takes ~30 seconds)"):
        (tokenizer, emb_mat,
         bilstm, cnn,
         bert_model, bert_tokenizer,
         device) = load_all_models()

    st.success("All models loaded and ready.")

    # ── Input section ─────────────────────────────────────────
    st.markdown("### Enter a comment to classify")

    # Example selector
    example_choice = st.selectbox(
        "Or pick an example:",
        ["(type your own)"] + list(EXAMPLE_COMMENTS.keys())
    )

    if example_choice != "(type your own)":
        default_text = EXAMPLE_COMMENTS[example_choice]
    else:
        default_text = ""

    user_input = st.text_area(
        label="Comment text",
        value=default_text,
        height=120,
        placeholder="Type or paste a comment here...",
        label_visibility="collapsed"
    )

    col_btn, col_info = st.columns([1, 5])
    with col_btn:
        run_btn = st.button(" Classify", type="primary",
                            use_container_width=True)
    with col_info:
        st.caption(f"Threshold: {THRESHOLD} — probabilities above this are flagged as toxic")

    # ── Results ───────────────────────────────────────────────
    if run_btn and user_input.strip():
        with st.spinner("Running all 3 models..."):
            probs_bilstm = predict_bilstm_cnn(bilstm, user_input, tokenizer)
            probs_cnn    = predict_bilstm_cnn(cnn,    user_input, tokenizer)
            probs_bert   = predict_bert(bert_model, bert_tokenizer,
                                        user_input, device)

        st.markdown("---")
        st.markdown("### Results")

        c1, c2, c3 = st.columns(3)
        render_confidence_bars(probs_bilstm, "BiLSTM",  c1)
        render_confidence_bars(probs_cnn,    "CNN",     c2)
        render_confidence_bars(probs_bert,   "BERT",    c3)

        # Agreement summary
        st.markdown("---")
        st.markdown("### Model agreement")

        agree_data = []
        for i, label in enumerate(LABEL_COLS):
            b = probs_bilstm[i] >= THRESHOLD
            c = probs_cnn[i]    >= THRESHOLD
            r = probs_bert[i]   >= THRESHOLD
            votes = sum([b, c, r])
            agree_data.append({
                'Label':   label.replace('_',' ').title(),
                'BiLSTM':  '' if b else '—',
                'CNN':     '' if c else '—',
                'BERT':    '' if r else '—',
                'Votes':   f"{votes}/3",
                'Consensus': '🔴 Flagged' if votes >= 2 else '🟢 Clean'
            })

        import pandas as pd
        st.dataframe(
            pd.DataFrame(agree_data),
            hide_index=True,
            use_container_width=True
        )

    elif run_btn and not user_input.strip():
        st.warning("Please enter a comment first.")

    # ── About section ─────────────────────────────────────────
    with st.expander("About this project"):
        st.markdown("""
        **Deep Learning for Toxic Comment Classification**

        This app compares three deep learning architectures trained on the
        [Jigsaw Toxic Comment Classification dataset](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge)
        (159,571 Wikipedia comments, 6 toxic labels).

        | Model | Embedding | Architecture |
        |---|---|---|
        | BiLSTM | GloVe 100d | Bidirectional LSTM + GlobalMaxPool |
        | CNN | GloVe 100d | Parallel Conv1D (filters 2,3,4) |
        | BERT | Contextual 768d | Fine-tuned bert-base-uncased |

        **Labels detected:** toxic · severe toxic · obscene · threat · insult · identity hate

        A comment can be flagged for multiple labels simultaneously
        (multi-label classification with sigmoid outputs).
        """)


if __name__ == '__main__':
    main()