"""Tầng 1 trên chuỗi thời gian: mạng nơ-ron đọc lịch sử trả nợ từng tháng của mỗi khách.

    python -m src.sequence gru gru_shuffle transformer

Mỗi khách là một ma trận 96 tháng x 22 kênh, ghép từ trả góp, POS, thẻ và bureau_balance.
Mạng chỉ thấy chuỗi này, không thấy hồ sơ khách. Điểm của nó sau đó đưa vào LightGBM.

    gru          đọc các tháng từ cũ đến mới
    gru_shuffle  đối chứng: xáo trộn thứ tự tháng. Kém gru bao nhiêu thì thứ tự có ích bấy nhiêu
    transformer  self-attention, có mã vị trí theo tháng

Cần GPU. Kết quả: outputs/seq_<tên>.pkl, dạng {cặp fold: bảng theo khách} như src/stage1.py.
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from src.config import ID_COL, OUTPUT_DIR, SEED
from src.data import load_table
from src.features_v2 import load_instalments
from src.nested import PAIRS, held_out

MONTHS = 96
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VARIANTS = ["gru", "gru_shuffle", "transformer"]


# ---------------------------------------------------------------- dựng chuỗi


class Grid:
    """Cộng các dòng lịch sử vào ô (khách, tháng). Tháng 95 là tháng gần nhất."""

    def __init__(self, ids):
        self.pos = pd.Series(np.arange(len(ids)), index=ids)
        self.n = len(ids)
        self.names, self.channels = [], []

    def cells(self, ids, month):
        row = self.pos.reindex(ids).to_numpy()
        month = np.minimum(np.asarray(month), -1) + MONTHS   # -1 (tháng trước) thành 95
        ok = ~np.isnan(row) & (month >= 0)
        return ok, (row[ok] * MONTHS + month[ok]).astype("int64")

    def total(self, cells, values=None):
        return np.bincount(cells, weights=values, minlength=self.n * MONTHS)

    def add(self, name, values):
        self.names.append(name)
        self.channels.append(np.nan_to_num(values).clip(-10, 10).astype("float16").reshape(self.n, MONTHS))


def build_sequences(ids):
    """Trả về X (khách, tháng, kênh), mask (tháng nào tính từ lúc khách bắt đầu có lịch sử)."""
    grid = Grid(ids)
    money = lambda v: np.log1p(np.maximum(v, 0)) / 5   # đưa số tiền về cỡ 0 đến 3
    seen = np.zeros(grid.n * MONTHS, bool)

    def average(cells, count, values):
        return grid.total(cells, np.nan_to_num(values)) / np.maximum(count, 1)

    d = load_instalments()
    ok, c = grid.cells(d[ID_COL], np.floor(d["DUE"] / 30.4375))
    d, n = d[ok], grid.total(c)
    late = d["DAYS_LATE"].clip(upper=90).to_numpy()
    grid.add("inst_n", np.log1p(n))
    grid.add("inst_late", average(c, n, d["IS_LATE"].to_numpy()))
    grid.add("inst_days_late", average(c, n, late) / 10)
    grid.add("inst_days_weighted", average(c, n, d["LATE_WEIGHTED"].clip(upper=90).to_numpy()) / 10)
    grid.add("inst_underpaid", average(c, n, d["IS_UNDERPAID"].to_numpy()))
    grid.add("inst_split", average(c, n, (d["N_PAYMENTS"] > 1).to_numpy().astype(float)))
    grid.add("inst_due", money(grid.total(c, d["AMT_INSTALMENT"].to_numpy())))
    grid.add("inst_paid", money(grid.total(c, d["AMT_PAYMENT"].fillna(0).to_numpy())))
    seen |= n > 0

    d = load_table("POS_CASH_balance", usecols=[ID_COL, "MONTHS_BALANCE", "CNT_INSTALMENT_FUTURE",
                                                "NAME_CONTRACT_STATUS", "SK_DPD", "SK_DPD_DEF"])
    ok, c = grid.cells(d[ID_COL], d["MONTHS_BALANCE"])
    d, n = d[ok], grid.total(c)
    grid.add("pos_n", np.log1p(n))
    grid.add("pos_left", np.log1p(grid.total(c, d["CNT_INSTALMENT_FUTURE"].fillna(0).to_numpy())))
    grid.add("pos_dpd", average(c, n, np.log1p(d["SK_DPD"].to_numpy())))
    grid.add("pos_dpd_def", average(c, n, np.log1p(d["SK_DPD_DEF"].to_numpy())))
    grid.add("pos_done", average(c, n, (d["NAME_CONTRACT_STATUS"] == "Completed").to_numpy().astype(float)))
    seen |= n > 0

    d = load_table("credit_card_balance", usecols=[
        ID_COL, "MONTHS_BALANCE", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL", "AMT_DRAWINGS_CURRENT",
        "AMT_DRAWINGS_ATM_CURRENT", "AMT_PAYMENT_CURRENT", "SK_DPD_DEF"]).fillna(0)
    ok, c = grid.cells(d[ID_COL], d["MONTHS_BALANCE"])
    d, n = d[ok], grid.total(c)
    balance = grid.total(c, d["AMT_BALANCE"].to_numpy())
    limit = grid.total(c, d["AMT_CREDIT_LIMIT_ACTUAL"].to_numpy())
    grid.add("card_n", np.log1p(n))
    grid.add("card_used", balance / np.maximum(limit, 1) * (limit > 0))
    grid.add("card_balance", money(balance))
    grid.add("card_drawn", money(grid.total(c, d["AMT_DRAWINGS_CURRENT"].to_numpy())))
    grid.add("card_atm", money(grid.total(c, d["AMT_DRAWINGS_ATM_CURRENT"].to_numpy())))
    grid.add("card_paid", money(grid.total(c, d["AMT_PAYMENT_CURRENT"].to_numpy())))
    grid.add("card_dpd_def", average(c, n, np.log1p(d["SK_DPD_DEF"].to_numpy())))
    seen |= n > 0

    owner = load_table("bureau", usecols=[ID_COL, "SK_ID_BUREAU"]).set_index("SK_ID_BUREAU")[ID_COL]
    d = load_table("bureau_balance")
    ok, c = grid.cells(d["SK_ID_BUREAU"].map(owner), d["MONTHS_BALANCE"])
    status = d["STATUS"][ok]
    level = status.map({"1": 1, "2": 2, "3": 3, "4": 4, "5": 5}).fillna(0).to_numpy()
    n = grid.total(c, status.isin(list("012345")).to_numpy().astype(float))
    grid.add("bureau_open", np.log1p(n))
    grid.add("bureau_level", grid.total(c, level) / np.maximum(n, 1))
    seen |= grid.total(c) > 0

    X = np.stack(grid.channels, axis=2)
    # Từ tháng đầu tiên có dữ liệu trở đi đều tính, kể cả tháng trống ở giữa
    mask = np.maximum.accumulate(seen.reshape(grid.n, MONTHS), axis=1)
    return X, mask, grid.names


# ---------------------------------------------------------------- mạng


class SequenceNet(nn.Module):
    def __init__(self, n_channels, kind, width=64):
        super().__init__()
        self.kind = kind
        self.inp = nn.Sequential(nn.Linear(n_channels, width), nn.LayerNorm(width), nn.GELU())
        if kind == "transformer":
            self.place = nn.Parameter(torch.zeros(1, MONTHS, width))
            layer = nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0.1, batch_first=True,
                                               norm_first=True, activation="gelu")
            self.body = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        else:
            self.body = nn.GRU(width, width, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(width * 3, width), nn.GELU(),
                                  nn.Dropout(0.3), nn.Linear(width, 1))

    def forward(self, x, mask):
        h = self.inp(x) * mask[..., None]
        if self.kind == "transformer":
            h = self.body(h + self.place, src_key_padding_mask=~mask)
        else:
            h, _ = self.body(h)
        m = mask[..., None]
        mean = (h * m).sum(1) / m.sum(1)
        top = h.masked_fill(~m, -1e4).amax(1)
        # Tháng cuối, trung bình và lớn nhất trên các tháng có lịch sử
        return self.head(torch.cat([h[:, -1], mean, top], dim=1)).squeeze(1)


def shuffle_months(X, mask, seed):
    """Xáo trộn các tháng có lịch sử của từng khách, giữ nguyên nội dung mỗi tháng."""
    rng = np.random.default_rng(seed)
    out = np.empty_like(X)
    for start in range(0, len(X), 20000):
        part = slice(start, start + 20000)
        key = rng.random(mask[part].shape) + mask[part]   # tháng trống vẫn đứng trước
        order = np.argsort(key, axis=1)
        out[part] = np.take_along_axis(X[part], order[..., None], axis=1)
    return out


def predict(net, X, mask, idx, batch=8192):
    net.eval()
    out = []
    with torch.no_grad(), torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
        for part in idx.split(batch):
            out.append(net(X[part].float(), mask[part]).float().cpu())
    return torch.cat(out).numpy()


def fit_one(X, mask, y, fit, stop, kind, seed, epochs, batch=512):
    """Train một mạng, giữ lại epoch có AUC cao nhất trên tập stop (10% của phần train)."""
    torch.manual_seed(seed)
    net = SequenceNet(X.shape[2], kind).to(DEVICE)
    steps = epochs * (len(fit) // batch)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps + 1)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    best, state = 0, None
    y_stop = y[stop].cpu().numpy()
    for _ in range(epochs):
        net.train()
        order = fit[torch.randperm(len(fit), device=fit.device)]
        for part in order.split(batch):
            if len(part) < batch:
                continue
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                loss = nn.functional.binary_cross_entropy_with_logits(net(X[part].float(), mask[part]), y[part])
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        auc = roc_auc_score(y_stop, predict(net, X, mask, stop))
        if auc > best:
            best, state = auc, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return net, best


def sequence_scores(X, mask, ids, fold, target, name, epochs=8, n_seeds=2):
    """Trả về {cặp fold: bảng điểm theo khách}, cùng dạng với src/stage1.py."""
    kind = "transformer" if name == "transformer" else "gru"
    if name.endswith("shuffle"):
        X = shuffle_months(X, mask, SEED)
    has = mask.any(1)   # khách không có lịch sử thì để trống điểm
    f = fold.reindex(ids)
    X, M = torch.from_numpy(X).to(DEVICE), torch.from_numpy(mask).to(DEVICE)
    y = torch.tensor(target.reindex(ids).fillna(0).to_numpy(), dtype=torch.float32, device=DEVICE)
    out, aucs = {}, []
    for p in PAIRS:
        start = time.time()
        hold = held_out(f, p).to_numpy()
        train = np.random.default_rng(SEED).permutation(np.flatnonzero(~hold & has))
        cut = len(train) // 10
        stop, fit = (torch.from_numpy(a).to(DEVICE) for a in (train[:cut], train[cut:]))
        rows = np.flatnonzero(hold & has)
        score = np.zeros(len(rows))
        for s in range(n_seeds):
            net, _ = fit_one(X, M, y, fit, stop, kind, SEED + s, epochs)
            score += predict(net, X, M, torch.from_numpy(rows).to(DEVICE)) / n_seeds
        out[p] = pd.DataFrame({f"SEQ_{name}".upper(): score.astype("float32")}, index=ids[rows])
        known = f.to_numpy()[rows] >= 0
        aucs.append(roc_auc_score(target.reindex(ids[rows][known]), score[known]))
        print(f"  {name} bỏ fold {p}: AUC {aucs[-1]:.4f} ({time.time() - start:.0f} giây)", flush=True)
    print(f"{name}: AUC đứng riêng {np.mean(aucs):.4f}", flush=True)
    return out


def main(names):
    from src.improve import load_clients
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _, _, fold, target = load_clients()
    start = time.time()
    X, mask, channels = build_sequences(fold.index)
    print(f"Chuỗi: {X.shape}, {len(channels)} kênh, {mask.any(1).mean():.1%} khách có lịch sử, "
          f"{time.time() - start:.0f} giây, chạy trên {DEVICE}", flush=True)
    for name in names:
        scores = sequence_scores(X, mask, fold.index, fold, target, name)
        pd.to_pickle(scores, OUTPUT_DIR / f"seq_{name}.pkl")


if __name__ == "__main__":
    main(sys.argv[1:] or VARIANTS)
