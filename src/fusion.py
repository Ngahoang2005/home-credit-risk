"""Mạng nơ-ron học thẳng từ ba nguồn: hồ sơ khách, chuỗi tháng và từng khoản vay cũ.

    python -m src.fusion prepare                 # tính và lưu đầu vào, chỉ cần CPU
    python -m src.fusion tab fusion              # train các bản, cần GPU

        hồ sơ + feature ──> embedding từng cột ──┬───────────────────────────┐
                                                 │ câu hỏi (query)           │
        96 tháng trả nợ ──> GRU ──────────> cross-attention ──> vector ──────┼─> 16 MLP chung
        các khoản vay cũ ─> Transformer ──> cross-attention ──> vector ──────┘   trọng số ──> xác suất

Cross-attention: hồ sơ của khách quyết định nên nhìn kỹ tháng nào, khoản vay nào.
16 MLP dùng chung phần lớn trọng số (ý tưởng TabM, ICLR 2025), lấy trung bình cho ổn định.

Các bản để biết nhánh nào có ích, mọi thứ khác giữ nguyên:
    tab         chỉ hồ sơ và feature
    tab_months  thêm chuỗi tháng
    tab_loans   thêm từng khoản vay
    fusion      đủ ba nhánh
    loans_aux   tab_loans, thêm một bài tập phụ: từng khoản vay phải tự đoán được nhãn của khách
    fusion_aux  fusion, bài tập phụ cho cả khoản vay và GRU
    tab_row     tab, thêm điểm tầng 1 của mô hình chấm từng khoản vay (src/stage1.py)

Bài tập phụ (deep supervision): khi học chung, hồ sơ đã đủ mạnh nên nhánh lịch sử nhận rất ít tín
hiệu sửa sai. Bắt nhánh đó tự đoán nhãn thì nó phải học được cách đọc lịch sử.
tab_row cần stage1_loan.pkl và stage1_bureau.pkl do `python -m src.improve row` ghi ra.

Dùng cùng 5 fold như LightGBM. Ghi outputs/pred_net_<tên>.csv, cùng dạng với src/improve.py.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from pandas.api.types import is_numeric_dtype
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer
from torch import nn

from src.config import ID_COL, N_FOLDS, OUTPUT_DIR, SEED
from src.nested import TEST, train_columns, valid_versions
from src.sequence import DEVICE, build_sequences

# Tên: (dùng chuỗi tháng, dùng khoản vay, bài tập phụ)
VARIANTS = {"tab": (False, False, False), "tab_months": (True, False, False), "tab_loans": (False, True, False),
            "fusion": (True, True, False), "loans_aux": (False, True, True), "fusion_aux": (True, True, True),
            "tab_row": (False, False, False)}
AUX_WEIGHT = 0.3
CACHE = OUTPUT_DIR / "fusion_inputs"
MAX_LOANS = 20     # số khoản gần nhất giữ lại cho mỗi loại
EPOCHS = int(os.environ.get("EPOCHS", 10))
N_SEEDS = int(os.environ.get("NET_SEEDS", 1))


# ---------------------------------------------------------------- chuẩn bị đầu vào


def encode(df):
    """Cột số thành phân phối chuẩn (ô trống = 0), cột chữ thành mã số (ô trống = 0)."""
    num = [c for c in df if is_numeric_dtype(df[c])]
    cat = [c for c in df if c not in num]
    values = df[num].astype("float32").replace([np.inf, -np.inf], np.nan)
    empty = values.isna()
    keep = [c for c in num if values[c].nunique() > 1]
    values, empty = values[keep], empty[keep]
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=100_000, random_state=SEED)
    X = np.nan_to_num(qt.fit_transform(values)).clip(-4, 4).astype("float16")
    # Dấu hiệu "bị trống": nhiều cột trống giống hệt nhau nên mỗi kiểu chỉ giữ một lần
    flags = [empty[c].to_numpy() for c in keep if 0.005 < empty[c].mean() < 0.995]
    flags = list({np.packbits(f).tobytes(): f for f in flags}.values())
    miss = np.stack(flags, axis=1).astype("float16") if flags else np.zeros((len(df), 0), "float16")
    codes = np.stack([df[c].astype("category").cat.codes.to_numpy() + 1 for c in cat], axis=1) if cat \
        else np.zeros((len(df), 0))
    sizes = [int(codes[:, i].max()) + 1 for i in range(codes.shape[1])]
    return np.hstack([X, miss]), codes.astype("int16"), sizes


def loan_tokens(rows, order_col, ids, drop):
    """Xếp các khoản vay của mỗi khách thành MAX_LOANS ô, khoản mới nhất ở ô đầu."""
    rows = rows[rows[ID_COL].isin(ids)].sort_values([ID_COL, order_col], ascending=[True, False])
    slot = rows.groupby(ID_COL).cumcount().to_numpy()
    rows, slot = rows[slot < MAX_LOANS], slot[slot < MAX_LOANS]
    X, codes, sizes = encode(rows.drop(columns=[ID_COL, *drop]))
    place = pd.Series(np.arange(len(ids)), index=ids)
    who = place.loc[rows[ID_COL]].to_numpy()
    out = np.zeros((len(ids), MAX_LOANS, X.shape[1]), "float16")
    out_codes = np.zeros((len(ids), MAX_LOANS, codes.shape[1]), "int16")
    mask = np.zeros((len(ids), MAX_LOANS), bool)
    out[who, slot], out_codes[who, slot], mask[who, slot] = X, codes, True
    return dict(x=out, c=out_codes, mask=mask, sizes=sizes)


def prepare():
    from src.improve import ALL_WIDE, Data
    CACHE.mkdir(parents=True, exist_ok=True)
    data = Data([])
    x, c, sizes = encode(data.matrix(ALL_WIDE))
    loans = loan_tokens(data.loans, "DAYS_DECISION", data.ids, ["SK_ID_PREV"])
    bureau = loan_tokens(data.bureau, "DAYS_CREDIT", data.ids, ["SK_ID_BUREAU"])
    months, mask, _ = build_sequences(data.ids)
    y = data.target.reindex(data.ids).fillna(-1).to_numpy("float32")
    pd.to_pickle(dict(tab=dict(x=x, c=c, sizes=sizes), loans=loans, bureau=bureau,
                      months=dict(x=months, mask=mask), y=y, fold=data.fold.reindex(data.ids).to_numpy(),
                      ids=data.ids.to_numpy()), CACHE / "inputs.pkl")
    print(f"Hồ sơ {x.shape}, {len(sizes)} cột chữ; khoản vay {loans['x'].shape}; "
          f"bureau {bureau['x'].shape}; tháng {months.shape}", flush=True)


# ---------------------------------------------------------------- mạng


class Codes(nn.Module):
    """Embedding cho nhiều cột chữ, nối lại thành một vector."""

    def __init__(self, sizes):
        super().__init__()
        self.tables = nn.ModuleList(nn.Embedding(n, min(12, n // 2 + 1)) for n in sizes)
        self.width = sum(t.embedding_dim for t in self.tables)

    def forward(self, c):
        parts = [t(c[..., i].long()) for i, t in enumerate(self.tables)]
        return torch.cat(parts, -1) if parts else c.new_zeros(*c.shape[:-1], 0, dtype=torch.float32)


class Look(nn.Module):
    """Cross-attention: câu hỏi từ hồ sơ khách, câu trả lời từ các ô lịch sử có dữ liệu."""

    def __init__(self, width):
        super().__init__()
        self.att = nn.MultiheadAttention(width, 4, dropout=0.1, batch_first=True)
        self.nothing = nn.Parameter(torch.zeros(1, 1, width))   # để khách không có lịch sử vẫn có chỗ nhìn
        self.norm = nn.LayerNorm(width)

    def forward(self, query, tokens, mask):
        tokens = torch.cat([self.nothing.expand(len(tokens), -1, -1), tokens], 1)
        mask = torch.cat([mask.new_ones(len(mask), 1), mask], 1)
        out, _ = self.att(query[:, None], tokens, tokens, key_padding_mask=~mask, need_weights=False)
        return self.norm(out[:, 0])


class FusionNet(nn.Module):
    def __init__(self, shape, use_months, use_loans, aux, width=64, hidden=384, members=16, drop=0.25):
        super().__init__()
        self.use_months, self.use_loans, self.members = use_months, use_loans, members
        self.aux = aux   # bật bài tập phụ
        n = shape["tab_x"]
        self.weight = nn.Parameter(torch.randn(n, 6) * 0.3)   # mỗi cột số có 6 đường gãy khúc riêng
        self.bias = nn.Parameter(torch.randn(n, 6) * 0.5)
        self.codes = Codes(shape["tab_sizes"])
        flat = n * 7 + self.codes.width
        self.ask = nn.Sequential(nn.Linear(n + self.codes.width, width), nn.LayerNorm(width))
        if use_months:
            self.month_in = nn.Sequential(nn.Linear(shape["months"], width), nn.LayerNorm(width), nn.GELU())
            self.gru = nn.GRU(width, width, batch_first=True)
            self.look_months = Look(width)
            self.month_guess = nn.Linear(width, 1)
            flat += width * 2
        if use_loans:
            self.loan_codes, self.bureau_codes = Codes(shape["loan_sizes"]), Codes(shape["bureau_sizes"])
            self.loan_in = nn.Linear(shape["loan_x"] + self.loan_codes.width, width)
            self.bureau_in = nn.Linear(shape["bureau_x"] + self.bureau_codes.width, width)
            layer = nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0.1, batch_first=True,
                                               norm_first=True, activation="gelu")
            self.loan_body = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
            self.look_loans = Look(width)
            self.loan_guess = nn.Linear(width, 1)
            flat += width
        # Mỗi thành viên nhìn đầu vào qua một bộ dấu cộng trừ riêng, còn lại dùng chung
        self.view = nn.Parameter(torch.randint(0, 2, (members, flat)).float() * 2 - 1)
        self.body = nn.Sequential(nn.Linear(flat, hidden), nn.ReLU(), nn.Dropout(drop),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(drop))
        self.out_w = nn.Parameter(torch.randn(members, hidden) * hidden ** -0.5)
        self.out_b = nn.Parameter(torch.full((members,), -2.4))   # log-odds của tỉ lệ vỡ nợ 8%

    def forward(self, b):
        x, c = b["tab_x"].float(), self.codes(b["tab_c"])
        parts = [x, torch.relu(x[..., None] * self.weight + self.bias).flatten(1), c]
        query = self.ask(torch.cat([x, c], 1))
        guesses = []   # (log-odds, trọng số) của các bài tập phụ
        if self.use_months:
            h, _ = self.gru(self.month_in(b["months_x"].float()) * b["months_mask"][..., None])
            if self.aux:
                guesses.append((self.month_guess(h[:, -1]), b["months_mask"].any(1, keepdim=True).float()))
            parts += [h[:, -1], self.look_months(query, h, b["months_mask"])]
        if self.use_loans:
            tokens = torch.cat([
                self.loan_in(torch.cat([b["loans_x"].float(), self.loan_codes(b["loans_c"])], -1)),
                self.bureau_in(torch.cat([b["bureau_x"].float(), self.bureau_codes(b["bureau_c"])], -1))], 1)
            mask = torch.cat([b["loans_mask"], b["bureau_mask"]], 1)
            # Ô đầu luôn mở, để khách không có khoản nào không làm attention chia cho 0
            safe = mask.clone()
            safe[:, 0] = True
            tokens = self.loan_body(tokens, src_key_padding_mask=~safe)
            if self.aux:   # mỗi khách nặng như nhau, dù có 1 hay 40 khoản
                guesses.append((self.loan_guess(tokens)[..., 0], mask / mask.sum(1, keepdim=True).clamp(min=1)))
            parts.append(self.look_loans(query, tokens, mask))
        h = self.body(torch.cat(parts, 1)[:, None] * self.view)   # (khách, thành viên, hidden)
        return (h * self.out_w).sum(-1) + self.out_b, guesses


# ---------------------------------------------------------------- train


class Batches:
    """Giữ mọi thứ trên GPU và cắt từng lô."""

    def __init__(self, d, use_months, use_loans):
        names = {"tab": ["x", "c"]}
        if use_months:
            names["months"] = ["x", "mask"]
        if use_loans:
            names |= {"loans": ["x", "c", "mask"], "bureau": ["x", "c", "mask"]}
        self.t = {f"{k}_{v}": torch.from_numpy(d[k][v]).to(DEVICE) for k, vs in names.items() for v in vs}
        self.shape = dict(tab_x=d["tab"]["x"].shape[1], tab_sizes=d["tab"]["sizes"], months=d["months"]["x"].shape[2],
                          loan_x=d["loans"]["x"].shape[2], loan_sizes=d["loans"]["sizes"],
                          bureau_x=d["bureau"]["x"].shape[2], bureau_sizes=d["bureau"]["sizes"])

    def __call__(self, idx):
        return {k: v[idx] for k, v in self.t.items()}


def predict(net, data, idx, batch=4096):
    net.eval()
    out = []
    with torch.no_grad(), torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
        for part in torch.as_tensor(idx, device=DEVICE).split(batch):
            out.append(torch.sigmoid(net(data(part))[0].float()).mean(1).cpu())
    return torch.cat(out).numpy()


def fit(data, y, fit_idx, stop_idx, flags, seed, batch=512):
    """Giữ lại epoch có AUC cao nhất trên stop_idx, tách từ phần train như LightGBM."""
    torch.manual_seed(seed)
    net = FusionNet(data.shape, *flags).to(DEVICE)
    fit_idx = torch.as_tensor(fit_idx, device=DEVICE)
    target = torch.from_numpy(y).to(DEVICE)
    steps = EPOCHS * (len(fit_idx) // batch)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps + 1, pct_start=0.15)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    best, state, log = 0, None, []
    for _ in range(EPOCHS):
        net.train()
        for part in fit_idx[torch.randperm(len(fit_idx), device=DEVICE)].split(batch):
            if len(part) < batch:
                continue
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                out, guesses = net(data(part))
                loss = nn.functional.binary_cross_entropy_with_logits(out, target[part][:, None].expand_as(out))
                for g, w in guesses:
                    each = nn.functional.binary_cross_entropy_with_logits(
                        g, target[part][:, None].expand_as(g), reduction="none")
                    loss = loss + AUX_WEIGHT * (each * w).sum() / w.sum().clamp(min=1)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        log.append(roc_auc_score(y[stop_idx], predict(net, data, stop_idx)))
        if log[-1] > best:
            best, state = log[-1], {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return net, log


class Stage1Columns:
    """Ghép điểm tầng 1 vào hồ sơ theo đúng quy tắc cặp fold của src/nested.py."""

    def __init__(self, d):
        found = [pd.read_pickle(OUTPUT_DIR / f"stage1_{n}.pkl") for n in ("loan", "bureau")]
        self.scores = {p: pd.concat([f[p] for f in found], axis=1) for p in found[0]}
        self.ids = pd.Index(d["ids"])
        self.fold = pd.Series(d["fold"], index=self.ids)
        self.tab = d["tab"]["x"]

    def versions(self, k):
        """Bốn bảng hồ sơ cho fold valid k: phần train giống nhau, phần valid và test khác nhau."""
        train = train_columns(self.scores, self.fold, k)
        rest = self.ids[self.fold.isin([k, TEST])]
        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=SEED).fit(train)
        out = []
        for part in valid_versions(self.scores, rest, k):
            extra = pd.concat([train, part]).reindex(self.ids)
            z = np.nan_to_num(qt.transform(extra)).clip(-4, 4)
            out.append(np.hstack([self.tab, z, extra[["S1_LOAN_mean", "S1_BUREAU_mean"]].isna()]).astype("float16"))
        return out


def run(d, name):
    flags = VARIANTS[name]
    data, y, fold = Batches(d, *flags[:2]), d["y"], d["fold"]
    stage1 = Stage1Columns(d) if name == "tab_row" else None
    test = np.flatnonzero(fold < 0)
    score, rows = np.zeros(len(y)), []
    for k in range(N_FOLDS):
        valid, train = np.flatnonzero(fold == k), np.flatnonzero((fold >= 0) & (fold != k))
        tabs = [data.t["tab_x"]]
        if stage1:
            tabs = [torch.from_numpy(v).to(DEVICE) for v in stage1.versions(k)]
            data.shape["tab_x"] = tabs[0].shape[1]
        for seed in range(SEED, SEED + N_SEEDS):
            start = time.time()
            a, b = train_test_split(train, test_size=0.1, stratify=y[train], random_state=seed)
            data.t["tab_x"] = tabs[0]
            net, log = fit(data, y, a, b, flags, seed)
            pred = 0
            for tab in tabs:
                data.t["tab_x"] = tab
                pred = pred + predict(net, data, np.r_[valid, test]) / len(tabs)
            score[valid] += pred[:len(valid)] / N_SEEDS
            score[test] += pred[len(valid):] / N_SEEDS / N_FOLDS
            auc = roc_auc_score(y[valid], pred[:len(valid)])
            rows.append({"experiment": f"net_{name}", "seed": seed, "fold": k, "auc": auc,
                         "epoch": int(np.argmax(log)) + 1})
            print(f"  net_{name} fold {k} seed {seed}: {auc:.5f}, epoch tốt nhất {rows[-1]['epoch']}/{EPOCHS} "
                  f"({time.time() - start:.0f} giây), dừng sớm: " + " ".join(f"{v:.4f}" for v in log), flush=True)
            pd.DataFrame(rows).to_csv(OUTPUT_DIR / f"net_runs_{name}.csv", index=False)
    pd.DataFrame({ID_COL: d["ids"], "FOLD": fold, "SCORE": score}).to_csv(
        OUTPUT_DIR / f"pred_net_{name}.csv", index=False)
    print(f"net_{name}: AUC trung bình {np.mean([r['auc'] for r in rows]):.5f}", flush=True)


if __name__ == "__main__":
    chosen = sys.argv[1:] or ["prepare", *VARIANTS]
    if "prepare" in chosen:
        prepare()
    if set(chosen) & set(VARIANTS):
        inputs = pd.read_pickle(CACHE / "inputs.pkl")
        for variant in [v for v in chosen if v in VARIANTS]:
            run(inputs, variant)
