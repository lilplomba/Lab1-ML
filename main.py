"""Лабораторная работа 1. Вариант 1."""

import sys, warnings
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats, signal, interpolate, io, sparse, ndimage
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.datasets import load_sample_image


def read(path, header=True):
    ext = Path(path).suffix
    if ext == ".mat":
        m = io.loadmat(path)
        v = (
            m["data"]
            if "data" in m
            else next(
                a
                for k, a in m.items()
                if not k.startswith("_") and a.ndim == 2 and a.dtype.kind in "iuf"
            )
        )
        d = pd.DataFrame(
            v,
            columns=np.char.strip(m["headers"].ravel())
            if header and "headers" in m
            else None,
        )
    elif ext == ".xlsx":
        d = pd.read_excel(path, header=0 if header else None)
    else:
        d = pd.read_csv(path, sep=None, engine="python", header=0 if header else None)
    if not header or isinstance(d.columns, pd.RangeIndex):
        d.columns = [f"col{i + 1}" for i in range(d.shape[1])]
    return d


def save(d, path):
    if path.suffix == ".mat":
        io.savemat(
            str(path),
            dict(data=d.to_numpy(), headers=np.array(d.columns.tolist(), dtype=str)),
        )
    elif path.suffix == ".xlsx":
        d.to_excel(path, index=False)
    else:
        d.to_csv(path, index=False, sep="\t" if path.suffix == ".txt" else ",")


def clean(raw, interactive):
    d = (
        raw.apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .astype(float)
    )
    if not raw.equals(d) or d.isna().any().any():
        warnings.warn(
            f"Пустые: {raw.isna().sum().to_dict()}, неверные: {(raw.notna() & d.isna()).sum().to_dict()}, типы: {raw.dtypes.to_dict()}"
        )
        if interactive:
            input("Enter — привести к float64, ошибки заменить на NaN ")
    while d.isna().any().any():
        i, j = np.argwhere(d.isna().values)[0]
        print("Строка Excel", d.index[i] + 3, d.columns[j])
        k = (
            input(
                "1 удалить строки, 2 среднее, 3 предыдущее, 4 следующее, 5 ноль, 6 вручную, 7 интерполяция > "
            )
            if interactive
            else "7"
        )
        if k == "1":
            d = d.dropna()
        elif k == "2":
            d = d.fillna(d.mean())
        elif k == "3":
            d = d.ffill()
        elif k == "4":
            d = d.bfill()
        elif k == "5":
            d = d.fillna(0)
        elif k == "6":
            d.iat[i, j] = float(input("Значение > "))
        elif k == "7":
            d = d.interpolate(limit_direction="both")
            if d.isna().any().any():
                raise ValueError("Пустой столбец")
    return d


def scale(x, bounds=None):
    if bounds is None:
        base, span, a, b = x.mean(0), x.std(0, ddof=1), 0, 1
    else:
        base, span, (a, b) = x.min(0), np.ptp(x, axis=0), bounds
    factor = np.where(span == 0, 1, span) / (b - a)
    return (x - base) / factor + a, (base, factor, a)


def inverse(z, params):
    base, factor, a = params
    return (z - a) * factor + base


def split(x, ratio):
    r = np.asarray(ratio, float)
    if r.shape != (3,) or np.any(r < 0) or not r.sum():
        raise ValueError("Нужны три доли")
    return dict(
        zip(
            ["_train", "_val", "_test"],
            np.split(x, np.rint(len(x) * r.cumsum()[:2] / r.sum()).astype(int)),
        )
    )


def window(x, w):
    return np.lib.stride_tricks.sliding_window_view(x, w, axis=0)


def average(x, w):
    return window(x, w).mean(-1)


if __name__ == "__main__":
    seed = 42
    rng = np.random.default_rng(seed)
    out = Path("results")
    out.mkdir(exist_ok=True)

    def file(name, ext="csv"):
        return out / f"{name}_{datetime.now():%Y%m%d_%H%M%S_%f}.{ext}"

    def fig(name):
        plt.tight_layout()
        plt.savefig(file(name, "png"), dpi=165)
        plt.close()

    plt.rcParams.update(
        {
            "figure.figsize": (9, 3.4),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.4,
        }
    )
    raw = pd.read_excel("data.xlsx", header=1, usecols="A:B")
    print(raw.to_string())
    d = clean(raw, "--menu" in sys.argv)
    X = d.to_numpy()
    x, y = X.T
    n = len(x)
    t = np.arange(n)
    for ext in ["xlsx", "csv", "txt", "mat"]:
        path = file("clean", ext)
        save(d, path)
        pd.testing.assert_frame_equal(read(path), d, check_dtype=False)
    for label, v in split(X, [75, 10, 15]).items():
        save(pd.DataFrame(v, columns=d.columns), file("X" + label))
    ordered = np.sort(X, axis=0)
    print(pd.DataFrame(ordered, columns=d.columns).to_string())
    summary = []
    _, axes = plt.subplots(2, 2, figsize=(9, 6))
    for j, (key, v) in enumerate(d.items()):
        mu, s = v.mean(), v.std()
        modes = v.mode()
        mode = "нет" if len(modes) == n else str(modes.tolist())
        ci = stats.t.interval(0.95, n - 1, loc=mu, scale=s / np.sqrt(n))
        vi = (n - 1) * s**2 / stats.chi2.ppf([0.975, 0.025], n - 1)
        summary.append(
            [
                key,
                mu,
                v.var(),
                mode,
                v.median(),
                *ci,
                *vi,
                np.linalg.norm(v, 1),
                np.linalg.norm(v),
            ]
        )
        a, b = axes[:, j]
        a.hist(v, bins=14, density=True, color="#218087", edgecolor="white")
        a.axvline(mu, color="navy", label=f"Среднее {mu:.2f}")
        a.axvline(
            v.median(), color="orange", ls="--", label=f"Медиана {v.median():.2f}"
        )
        a.legend(fontsize=9)
        a.set_title(f"{key}   •   Дисперсия {v.var():.2f}   •   Мода: {mode}")
        a.set_ylabel("Плотность")
        b.step(ordered[:, j], (t + 1) / n, where="post")
        b.set(xlabel=key, ylabel="Fₙ")
    fig("distribution")

    def table(name, rows, cols):
        df = pd.DataFrame(rows, columns=cols.split())
        print(name, df.to_string(index=False))
        save(df, file(name))

    table(
        "stats",
        summary,
        "column mean var mode median mean_lo mean_hi var_lo var_hi L1 L2",
    )
    plt.scatter(x, y, s=12, color="#177e89", label="Наблюдения")
    plt.plot(
        average(x, 11), average(y, 11), color="#cd5629", label="Среднее по 11 точкам"
    )
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    fig("data")
    # 20–32
    r, p = stats.pearsonr(x, y)
    table(
        "tests",
        [
            ["Pearson", r, p],
            ["KS", *stats.kstest(x, "uniform", args=(x.min(), np.ptp(x)))],
            ["Shapiro", *stats.shapiro(y)],
        ],
        "test statistic p",
    )
    lag = signal.correlation_lags(n, n)
    cc = signal.correlate(x - x.mean(), y - y.mean()) / (n * x.std() * y.std())
    save(
        pd.DataFrame(dict(lag=lag, correlation=cc, convolution=signal.convolve(x, y))),
        file("signals"),
    )
    print("cov dot peak", d.cov().iloc[0, 1], x @ y, lag[cc.argmax()])
    _, ax = plt.subplots(1, 2)
    ax[0].plot(lag, cc)
    ax[0].set(xlabel="Сдвиг", ylabel="Корреляция")
    ax[1].plot(lag + n - 1, signal.convolve(x, y))
    ax[1].set(xlabel="Индекс", ylabel="Свёртка")
    fig("signals")
    grid = np.linspace(0, n - 1, 5 * n)
    cubic = interpolate.interp1d(t, X, kind="cubic", axis=0)(grid)
    spline = interpolate.CubicSpline(t, X, bc_type="natural")(grid)
    # Векторное произведение для последовательных троек
    end = n - n % 3
    cross = np.cross(x[:end].reshape(-1, 3), y[:end].reshape(-1, 3))
    np.savez(
        file("arrays", "npz"),
        diff=np.diff(X, axis=0),
        gradient=np.gradient(X, axis=0),
        cross=cross,
        ordered=ordered,
        grid=grid,
        cubic=cubic,
        spline=spline,
        rolling=average(X, 11),
    )
    _, axes = plt.subplots(2, 3, figsize=(10, 5.5))
    for v, row, key in zip(X.T, axes, "xy"):
        f, h, S = signal.spectrogram(v, nperseg=32, noverlap=24, detrend=False)
        row[0].pcolormesh(h, f, 10 * np.log10(S + 1e-16), shading="auto")
        row[0].set(
            ylabel=key + " • частота", xlabel="Индекс", title="Спектрограмма, дБ"
        )
        f, P = signal.periodogram(v)
        row[1].semilogy(f[1:], P[1:])
        row[1].set_title("Периодограмма")
        amp = abs(np.fft.rfft(v)) / n
        amp[1 : (-1 if n % 2 == 0 else None)] *= 2
        row[2].plot(f, amp)
        row[2].set_title("Амплитуда")
        for a in row[1:]:
            a.set_xlabel("Циклы / отсчёт")
    fig("spectra")
    # 33–37
    masks = [X > 0, X < 0, X == 0, abs(X) <= 1]
    print("masks", np.sum(masks, axis=1))
    layers = [X]
    errors = []
    _, axes = plt.subplots(1, 3, figsize=(10, 3))
    for name, bounds, ax in zip(
        ["MinMax", "Range", "Z"], [(0, 1), (-1, 1), None], axes
    ):
        z, params = scale(X, bounds)
        layers.append(z)
        model = MinMaxScaler(bounds) if bounds else StandardScaler()
        ref = model.fit_transform(X)
        own = inverse(z, params)
        back = model.inverse_transform(ref)
        errors.append(
            [name, *[abs(a).max() for a in [z - ref, own - X, back - X, own - back]]]
        )
        np.savez(
            file(name, "npz"),
            base=params[0],
            factor=params[1],
            offset=params[2],
            z=z,
            reference=ref,
            inverse=own,
            reference_inverse=back,
        )
        ax.plot(z[:, 1], color="teal", label="Расчёт")
        ax.plot(ref[:, 1], "--", color="orange", label="sklearn")
        ax.set(title=name + " • y", xlabel="Индекс")
    axes[0].legend()
    fig("scale")
    table("errors", errors, "method direct own sklearn difference")
    # 38–45
    import tensorflow as tf
    import torch
    from keras import ops

    tf.random.set_seed(seed)
    torch.manual_seed(seed)
    A = rng.integers(-5, 6, (4, n))
    W = rng.normal(size=(2, 3))
    B = rng.random((4, 3))
    at, xt, wt, bt = map(tf.convert_to_tensor, [A, X, W, B])
    ap, xp, wp, bp = map(torch.from_numpy, [A, X, W, B])
    u = tf.add(tf.matmul(tf.matmul(tf.cast(at, tf.float64), xt), wt), bt).numpy()
    v = (ap.double() @ xp @ wp + bp).numpy()
    T, P, Q = rng.random((3, 3, 10))

    def expression(lib, convert):
        a, b, c = map(convert, [T, P, Q])
        return lib.abs(lib.sin(a) - lib.exp(b) * lib.sqrt(c)).numpy()

    k = expression(ops, ops.convert_to_tensor)
    l = expression(torch, torch.from_numpy)
    print("tensor errors", abs(u - v).max(), abs(k - l).max())
    np.testing.assert_allclose(u, v, atol=1e-10)
    np.testing.assert_allclose(k, l, atol=1e-6)
    np.savez(
        file("tensor", "npz"),
        A=A,
        W=W,
        B=B,
        X=X,
        tf=u,
        torch=v,
        T=T,
        P=P,
        Q=Q,
        keras=k,
        torch_V=l,
    )
    # 46–49
    S = sparse.random(100000, 100000, density=1e-5, format="csr", random_state=rng)
    sparse.save_npz(file("sparse", "npz"), S)
    M = rng.random((100, 100))
    if np.linalg.matrix_rank(M) == 100:
        inv = np.linalg.inv(M)
        print("inverse error", abs(M @ inv - np.eye(100)).max())
        np.savez(file("matrix", "npz"), M=M, inverse=inv)
    F = np.stack(layers + masks, axis=-1)
    np.save(file("F", "npy"), F)
    rows = []
    _, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for label, D in [
        ("xy", F[:, :, 0]),
        ("xy + знак", F.reshape(n, -1)[:, [0, 8, 4]]),
        ("xy + интервал", F.reshape(n, -1)[:, [0, 8, 7]]),
    ]:
        for method, sc in [("MinMax", MinMaxScaler()), ("Z", StandardScaler())]:
            pipe = make_pipeline(sc, PCA(1))
            pc = pipe.fit_transform(D)
            rows.append(
                [label, method, pipe[-1].explained_variance_ratio_[0], pipe.score(D)]
            )
            if label == "xy" and method == "Z":
                axes[0].scatter(pc, y, s=8)
                axes[0].set(xlabel="PC1", ylabel="y")
    table("pca", rows, "features scale variance logL")
    axes[1].bar(np.arange(6), [q[-1] for q in rows], color=["teal", "orange"] * 3)
    axes[1].set(
        xticks=np.arange(6),
        xticklabels=["xy", "xy", "+ знак", "+ знак", "+ инт.", "+ инт."],
        ylabel="Среднее log L",
        title="MinMax / Z",
    )
    fig("projection")
    # 50
    rgb = load_sample_image("flower.jpg")[::3, ::3] / 255.0
    gray = rgb @ [0.299, 0.587, 0.114]
    counts, edges = np.histogram(gray, 256, range=(0, 1))
    cuts = edges[
        np.searchsorted(counts.cumsum(), gray.size * np.array([1 / 3, 2 / 3])) + 1
    ]
    plt.stairs(counts, edges, fill=True)
    for c in cuts:
        plt.axvline(c, color="orange")
    plt.xlabel("Яркость")
    plt.ylabel("Пиксели")
    fig("histogram")
    i, j = np.indices(gray.shape)
    radius = np.hypot(i - i.mean(), j - j.mean())
    blur = ndimage.gaussian_filter(rgb, (2, 2, 0))

    def compress(channel):
        model = PCA(12, svd_solver="full")
        return model.inverse_transform(model.fit_transform(channel))

    rec = np.stack([compress(c) for c in rgb.transpose(2, 0, 1)], axis=-1).clip(0, 1)
    print("image", cuts, np.sqrt(np.mean((rec - rgb) ** 2)))
    pics = {
        "Оригинал": rgb,
        **dict(zip("RGB", rgb.transpose(2, 0, 1))),
        "Поворот 40°": ndimage.rotate(rgb, 40),
        "Яркость": gray,
    }
    for idx in range(3):
        pics[f"Слой {idx + 1}"] = gray * (np.digitize(gray, cuts) == idx)
    pics.update(
        {
            "Рамка": rgb * (radius[..., None] < min(gray.shape) / 2 - 4),
            "Шум": rgb + rng.normal(0, 0.07, rgb.shape),
            "Размытие": blur,
            "Резкость": 2 * rgb - blur,
            "PCA • 12": rec,
        }
    )
    _, axes = plt.subplots(4, 4, figsize=(10, 8))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (key, img) in zip(axes.flat, pics.items()):
        img = img.clip(0, 1)
        plt.imsave(file(key.replace(" ", "_"), "png"), img, cmap="gray", vmin=0, vmax=1)
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(key)
    fig("gallery")
