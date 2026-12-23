"""Figures for Sections 10.filters (filters at work), 10.pooling (pooling on a
feature map), 10.cnnvsdense (MNIST, dense against convolutional) and
10.fourier (Fourier filters) of Chapter 10.

Everything is computed here from the chapter's own convolution code
(BookPrograms/chapter10_convolutional_networks/cnn.py), the local mnist.npz,
and the grey photograph houses_photo.png in this directory (211 x 360 pixels,
a square with houses, converted from the 2025 lecture material).  The MNIST
comparison figure reads dense_vs_cnn.npz, written by
BookPrograms/chapter10_convolutional_networks/mnist_dense_vs_cnn.py.

Run from anywhere:  python3 ch10_filters_figures.py
Every number quoted in the text of those sections is printed.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "BookPrograms", "chapter10_convolutional_networks"))
from common import plt, np, save, DIRS, BASE          # noqa: E402
import cnn                                             # noqa: E402
from mnist_data import load_mnist                      # noqa: E402
from scipy.signal import correlate2d                   # noqa: E402

FIGDIR = os.path.join(BASE, DIRS[10])
RUN = os.environ.get("CH10_RUN", os.path.join(HERE, "..", "BookPrograms",
                                              "chapter10_convolutional_networks"))

# ---------------------------------------------------------------- the filters
FILTERS = {
    "vertical edges":   np.array([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]),
    "horizontal edges": np.array([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]),
    "diagonal /":       np.array([[0., 1., 2.], [-1., 0., 1.], [-2., -1., 0.]]),
    "diagonal \\":      np.array([[2., 1., 0.], [1., 0., -1.], [0., -1., -2.]]),
    "blur":             np.ones((3, 3)) / 9.0,
}


def correlate(X, W, P=0):
    """Cross-correlation of one image with one filter through the chapter's
    conv_forward, Eq. (10.crosscorr2d), with zero padding P."""
    Y, _ = cnn.conv_forward(X[None, None], W[None, None], np.zeros(1), 1, P)
    return Y[0, 0]


def draw_house(size=24):
    """A 24 x 24 drawing: walls, a gabled roof, a door and a window; 1 on 0."""
    H = np.zeros((size, size))
    H[12:22, 4:20] = 1.0                       # the walls
    for r in range(8):                         # the roof, apex at row 4
        H[4 + r, 12 - r - 1:12 + r + 1] = 1.0
    H[16:22, 10:14] = 0.0                      # the door
    H[14:17, 5:8] = 0.0                        # the window
    return H


def template(X, rows, cols):
    """Cut a patch out of X and make it zero-mean with unit norm."""
    T = X[rows, cols].copy()
    T -= T.mean()
    return T / np.linalg.norm(T)


def normalised_cross_correlation(X, T):
    """Eq. (10.ncc): the cosine between every patch of X and the template T."""
    h, w = T.shape
    ones = np.ones_like(T)
    mean = correlate2d(X, ones, mode="valid") / (h * w)
    sq = correlate2d(X ** 2, ones, mode="valid")
    var = np.maximum(sq - h * w * mean ** 2, 1e-12)
    num = correlate2d(X, T, mode="valid") - mean * T.sum()
    return num / np.sqrt(var)


def load_photo():
    from PIL import Image
    return np.asarray(Image.open(os.path.join(FIGDIR, "houses_photo.png")), dtype=float) / 255.0


def noticks(*axes):
    for a in axes:
        a.set_xticks([]); a.set_yticks([]); a.grid(False)


# ================================================================ Figure: digit
(_, _), (xte, yte) = load_mnist()
five = xte[int(np.argmax(yte == 5))]                   # the first five of the test set
fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
ax[0].imshow(five, cmap="gray"); ax[0].set_title(r"MNIST test image, $28\times28$")
for a, name in zip(ax[1:], ["vertical edges", "horizontal edges", "blur"]):
    Y = correlate(five, FILTERS[name])
    if name == "blur":
        a.imshow(Y, cmap="gray")
    else:
        v = np.abs(Y).max(); a.imshow(Y, cmap="RdBu_r", vmin=-v, vmax=v)
    a.set_title(f"{name}: $3\\times3$, $P=0$, $26\\times26$")
noticks(*ax)
save(fig, 10, "filters_digit")

# ================================================================ Figure: house
house = draw_house()
maps = {n: correlate(house, FILTERS[n], P=1) for n in list(FILTERS)[:4]}
T_roof = template(house, slice(3, 13), slice(4, 20))      # 10 x 16
roof = normalised_cross_correlation(house, T_roof)
r0, c0 = np.unravel_index(np.argmax(roof), roof.shape)
fig, ax = plt.subplots(1, 6, figsize=(16, 3.1))
ax[0].imshow(house, cmap="gray"); ax[0].set_title(r"a house, $24\times24$ pixels", fontsize=10)
for a, (n, Y) in zip(ax[1:5], maps.items()):
    v = np.abs(Y).max()
    a.imshow(Y, cmap="RdBu_r", vmin=-v, vmax=v)
    a.set_title(f"{n}\n$3\\times3$ filter, $P=1$: $24\\times24$", fontsize=9)
ax[5].imshow(roof, cmap="magma", vmin=-1, vmax=1)
ax[5].plot(c0, r0, "o", mfc="none", mec="cyan", ms=16, mew=1.5)
ax[5].set_title(f"template = the roof ($10\\times16$):\nnormalised cross-correlation, max {roof.max():.2f}", fontsize=9)
noticks(*ax)
save(fig, 10, "filters_house")
print(f"house: roof template max NCC {roof.max():.4f} at (row, col) = ({r0}, {c0}); "
      f"second largest {np.sort(roof.ravel())[-2]:.3f}; filter sums "
      + ", ".join(f"{FILTERS[n].sum():g}" for n in list(FILTERS)[:4]))

# ================================================================ Figure: photo
photo = load_photo()
pmaps = {"vertical edges (Sobel)": correlate2d(photo, FILTERS["vertical edges"], mode="valid"),
         "horizontal edges (Sobel)": correlate2d(photo, FILTERS["horizontal edges"], mode="valid"),
         "blur ($5\\times5$ mean)": correlate2d(photo, np.ones((5, 5)) / 25.0, mode="valid")}
T_win = template(photo, slice(79, 101), slice(173, 191))   # one double-arched window, 22 x 18
ncc = normalised_cross_correlation(photo, T_win)
peaks = np.argwhere(ncc > 0.7)
fig, ax = plt.subplots(1, 6, figsize=(16, 3.1), gridspec_kw={"width_ratios": [1.7, 1.7, 1.7, 1.7, 0.8, 1.7]})
ax[0].imshow(photo, cmap="gray"); ax[0].set_title(f"the photograph in grey, ${photo.shape[0]}\\times{photo.shape[1]}$", fontsize=9)
for a, (n, Y) in zip(ax[1:4], pmaps.items()):
    if "blur" in n:
        a.imshow(Y, cmap="gray")
    else:
        v = np.percentile(np.abs(Y), 99); a.imshow(Y, cmap="RdBu_r", vmin=-v, vmax=v)
    a.set_title(n, fontsize=9)
ax[4].imshow(T_win, cmap="gray"); ax[4].set_title(f"template: one window\n${T_win.shape[0]}\\times{T_win.shape[1]}$ pixels", fontsize=9)
ax[5].imshow(ncc, cmap="magma", vmin=0, vmax=1)
ax[5].plot(peaks[:, 1] + T_win.shape[1] // 2, peaks[:, 0] + T_win.shape[0] // 2, ".", color="cyan", ms=3)
ax[5].set_title("normalised cross-correlation\nwith the window; cyan: above 0.7", fontsize=9)
noticks(*ax)
save(fig, 10, "filters_photo")
print(f"photo: {photo.shape}, window template {T_win.shape}, NCC max {ncc.max():.3f}, "
      f"{len(peaks)} positions above 0.7")

# ================================================================ Figure: pooling
def shift_measures(img):
    """Move img one pixel to the right and compare the ReLU of the
    vertical-edge map, a, and its 2 x 2 max pooling, p, before and after.
    Returns, for a and for p: the fraction of values that are unchanged,
    the same fraction among the active values (non-zero before or after),
    and the relative change |a(Tx) - a(x)| / |a(x)|."""
    out = []
    a0 = cnn.relu(correlate(img, FILTERS["vertical edges"]))
    a1 = cnn.relu(correlate(np.roll(img, 1, axis=1), FILTERS["vertical edges"]))
    p0 = cnn.maxpool_forward(a0[None, None], 2, 2)[0][0, 0]
    p1 = cnn.maxpool_forward(a1[None, None], 2, 2)[0][0, 0]
    for u, v in ((a0, a1), (p0, p1)):
        eq, act = np.isclose(u, v), (u > 0) | (v > 0)
        out += [eq.mean(), eq[act].mean(), np.linalg.norm(v - u) / np.linalg.norm(u)]
    return np.array(out), a0, p0, p1


m5, A, Pmax, Pmax_s = shift_measures(five)                          # A: 26 x 26
Pavg = A.reshape(13, 2, 13, 2).mean(axis=(1, 3))
m1000 = np.mean([shift_measures(x)[0] for x in xte[:1000]], axis=0)
fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
v = A.max()
ax[0].imshow(A, cmap="Reds", vmin=0, vmax=v); ax[0].set_title(r"ReLU(vertical-edge map), $26\times26$")
ax[1].imshow(Pmax, cmap="Reds", vmin=0, vmax=v); ax[1].set_title(r"max pooling $2\times2$, $S=2$: $13\times13$")
ax[2].imshow(Pavg, cmap="Reds", vmin=0, vmax=v); ax[2].set_title(r"average pooling: $13\times13$")
ax[3].imshow(Pmax_s, cmap="Reds", vmin=0, vmax=v)
ax[3].set_title(f"max pooling, digit shifted 1 px right:\n{100*m5[4]:.0f}% of the active values unchanged")
noticks(*ax)
save(fig, 10, "pooling_maps")
print("pooling, one-pixel shift to the right; full map / after 2 x 2 max pooling")
for name, m in (("the five of the figure", m5), ("mean of the first 1000 test digits", m1000)):
    print(f"  {name}:")
    print(f"    values unchanged          {100*m[0]:5.1f}% / {100*m[3]:5.1f}%")
    print(f"    active values unchanged   {100*m[1]:5.1f}% / {100*m[4]:5.1f}%")
    print(f"    relative change           {m[2]:6.3f} / {m[5]:6.3f}")

# ================================================================ Figure: Fourier, 1D
N, cutoff = 256, 8.0
t = np.arange(N) / N
x = np.sin(2 * np.pi * 3 * t) + 0.35 * np.sin(2 * np.pi * 25 * t)
X = np.fft.fft(x)
nu = np.fft.fftfreq(N, d=1.0 / N)                      # signed bin frequencies in Hz (T = 1 s)
Hmask = (np.abs(nu) <= cutoff).astype(float)
y = np.fft.ifft(Hmask * X).real
h = np.fft.ifft(Hmask).real                            # the mask's impulse response
y_conv = np.array([np.sum(h * np.roll(x[::-1], n + 1)) for n in range(N)])   # (h (*) x)_n
Om = np.linspace(0, np.pi, 200)
low = 0.5 * (1 + np.cos(Om)); high = 0.5 * (1 - np.cos(Om))
x_low = 0.25 * np.roll(x, 1) + 0.5 * x + 0.25 * np.roll(x, -1)
fig, ax = plt.subplots(1, 4, figsize=(16, 3.2))
ax[0].plot(t, x, color="0.6", lw=1, label="input $x_n$")
ax[0].plot(t, y, color="C0", lw=2, label=f"mask $|\\nu|\\leq{cutoff:g}$ Hz")
ax[0].plot(t, x_low, color="C3", lw=1.2, ls="--", label="three-point average")
ax[0].set_xlabel("$t$ (s)"); ax[0].legend(fontsize=7)
ax[0].set_title(r"(a) $x_n=\sin(2\pi\,3t_n)+0.35\sin(2\pi\,25t_n)$", fontsize=9)
k = np.arange(N // 2)
ax[1].stem(k, 2 * np.abs(X[:N // 2]) / N, linefmt="0.6", markerfmt=" ", basefmt=" ")
ax[1].stem(k, 2 * np.abs((Hmask * X)[:N // 2]) / N, linefmt="C0", markerfmt=" ", basefmt=" ")
ax[1].axvline(cutoff, color="C0", ls=":", lw=1)
ax[1].set_xlim(0, 40); ax[1].set_xlabel(r"$\nu$ (Hz)"); ax[1].set_ylabel("$2|X_k|/N$")
ax[1].set_title("(b) the DFT: two lines; the mask keeps one", fontsize=9)
ax[2].plot(Om, low, color="C0", lw=2, label=r"$(1,2,1)/4$: $\cos^2(\Omega/2)$")
ax[2].plot(Om, high, color="C3", lw=2, label=r"$(-1,2,-1)/4$: $\sin^2(\Omega/2)$")
ax[2].plot(2 * np.pi * np.array([3, 25]) / N, np.cos(np.pi * np.array([3, 25]) / N) ** 2, "o", color="C0", ms=6)
ax[2].set_xlabel(r"$\Omega$ (radians per sample)"); ax[2].set_ylabel(r"gain $|H(\Omega)|$")
ax[2].set_xticks([0, np.pi / 2, np.pi]); ax[2].set_xticklabels(["0", r"$\pi/2$", r"$\pi$"]); ax[2].legend(fontsize=7)
ax[2].set_title("(c) gain of two three-tap filters", fontsize=9)
ax[3].plot(np.arange(-N // 2, N // 2) / N, np.fft.fftshift(h) * N, color="C0", lw=1.5)
ax[3].set_xlim(-0.25, 0.25); ax[3].set_xlabel("$t$ (s)"); ax[3].set_ylabel("$N\\,h_n$")
ax[3].set_title(f"(d) the mask as a kernel: $\\max|y-h\\circledast x|={np.max(np.abs(y - y_conv)):.0e}$", fontsize=9)
save(fig, 10, "fourier_1d")
print(f"fourier 1d: amplitudes 2|X_k|/N at 3 and 25 Hz: {2*abs(X[3])/N:.4f}, {2*abs(X[25])/N:.4f}; "
      f"max|y - sin(2 pi 3 t)| = {np.max(np.abs(y - np.sin(2*np.pi*3*t))):.1e}; "
      f"three-point gains at 3 and 25 Hz: {np.cos(np.pi*3/N)**2:.4f}, {np.cos(np.pi*25/N)**2:.4f}; "
      f"mask by convolution: {np.max(np.abs(y - y_conv)):.1e}")
xx, hh = np.array([1., 2., 3.]), np.array([1., 1.])
print("linear vs circular: np.convolve", np.convolve(xx, hh),
      " FFT N=3", np.round(np.fft.ifft(np.fft.fft(xx, 3) * np.fft.fft(hh, 3)).real, 6),
      " FFT N=4", np.round(np.fft.ifft(np.fft.fft(xx, 4) * np.fft.fft(hh, 4)).real, 6))

# ================================================================ Figure: responses
sigma = 0.02
tt = np.linspace(-0.08, 0.08, 401)
g = np.exp(-tt ** 2 / (2 * sigma ** 2)) / (np.sqrt(2 * np.pi) * sigma)
nu_c = np.linspace(0, 40, 401)
G = np.exp(-0.5 * (sigma * 2 * np.pi * nu_c) ** 2)
g3, g25 = np.exp(-0.5 * (sigma * 2 * np.pi * 3) ** 2), np.exp(-0.5 * (sigma * 2 * np.pi * 25) ** 2)
tc = np.linspace(0, 1, 1001)
f2 = np.sin(2 * np.pi * 3 * tc) + 0.35 * np.sin(2 * np.pi * 25 * tc)
f2s = g3 * np.sin(2 * np.pi * 3 * tc) + 0.35 * g25 * np.sin(2 * np.pi * 25 * tc)
fig, ax = plt.subplots(1, 5, figsize=(17, 3.1))
ax[0].plot(tt, g, color="C0", lw=2); ax[0].set_xlabel("$t$ (s)"); ax[0].set_ylabel(r"$h_\sigma(t)$")
ax[0].set_title(f"(a) Gaussian kernel, $\\sigma={sigma}$ s", fontsize=9)
ax[1].plot(nu_c, G, color="C3", lw=2); ax[1].set_xlabel(r"$\nu$ (Hz)"); ax[1].set_ylabel(r"$H_\sigma(2\pi\nu)$")
ax[1].plot([3, 25], [g3, g25], "ko", ms=5); ax[1].set_ylim(0, 1.1)
ax[1].set_title(r"(b) its gain $e^{-\sigma^2\omega^2/2}$", fontsize=9)
ax[2].plot(tc, f2, color="0.6", lw=1, label="input"); ax[2].plot(tc, f2s, color="C0", lw=2, label="Gaussian output")
ax[2].set_xlabel("$t$ (s)"); ax[2].legend(fontsize=7)
ax[2].set_title(f"(c) gains ${g3:.4f}$ at 3 Hz, ${g25:.5f}$ at 25 Hz", fontsize=9)
th = np.linspace(0, 2 * np.pi, 401)
ax[3].plot(th, np.sin(th), color="0.6", lw=1, label=r"$\sin t$")
ax[3].plot(th, np.maximum(0, np.sin(th)), color="C3", lw=2, label=r"$\mathrm{ReLU}(\sin t)$")
M = 4096; s = np.sin(2 * np.pi * np.arange(M) / M); c = np.abs(np.fft.fft(np.maximum(0, s))) / M
harm = [0, 1, 2, 4, 6]
ax[3].set_xticks([0, np.pi, 2 * np.pi]); ax[3].set_xticklabels(["0", r"$\pi$", r"$2\pi$"]); ax[3].legend(fontsize=7, loc="lower left")
ax[3].set_title("(d) a ReLU creates new frequencies:\n" + "  ".join(f"$|c_{j}|={2*c[j]/(1 + (j==0)):.3f}$" for j in harm), fontsize=8)
n = np.arange(0, 21); nn = np.linspace(0, 20, 401)
ax[4].plot(nn, np.cos(0.2 * np.pi * nn), color="C0", lw=1, label=r"$\cos(0.2\pi n)$")
ax[4].plot(nn, np.cos(0.8 * np.pi * nn), color="C3", lw=1, label=r"$\cos(0.8\pi n)$")
ax[4].plot(n[::2], np.cos(0.2 * np.pi * n[::2]), "ko", ms=6, mfc="none", label="kept by stride 2")
ax[4].set_xlabel("$n$"); ax[4].legend(fontsize=7, loc="lower left")
ax[4].set_title("(e) stride 2 cannot tell the two apart (aliasing)", fontsize=9)
save(fig, 10, "fourier_responses")
print(f"gaussian gains at 3 and 25 Hz: {g3:.10f}, {g25:.11f}; ReLU(sin) Fourier amplitudes "
      + ", ".join(f"c{j}={2*c[j]/(1+(j==0)):.4f}" for j in harm)
      + f"  (exact: 1/pi={1/np.pi:.4f}, 1/2, 2/(pi(4j^2-1)): {2/(np.pi*3):.4f}, {2/(np.pi*15):.4f}, {2/(np.pi*35):.4f})")

# ================================================================ Figure: Fourier, 2D
Hh, Ww = photo.shape
P = np.fft.fft2(photo)
ky = np.fft.fftfreq(Hh) * Hh; kx = np.fft.fftfreq(Ww) * Ww
KY, KX = np.meshgrid(ky, kx, indexing="ij")
R = np.sqrt(KX ** 2 + KY ** 2)
radius = 25
lowm = (R <= radius).astype(float)
p_low = np.fft.ifft2(lowm * P).real
p_high = np.fft.ifft2((1 - lowm) * P).real
W = FILTERS["vertical edges"]
hk = np.zeros((Hh, Ww))
for i in range(3):
    for j in range(3):
        hk[(-(i - 1)) % Hh, (-(j - 1)) % Ww] = W[i, j]       # cross-correlation = convolution with the reversed kernel
sobel_fft = np.fft.ifft2(np.fft.fft2(hk) * P).real
sobel_direct = correlate2d(photo, W, mode="same", boundary="wrap")
gain = np.abs(np.fft.fftshift(np.fft.fft2(hk)))
fig, ax = plt.subplots(1, 5, figsize=(16, 3.3))
ax[0].imshow(np.log10(np.abs(np.fft.fftshift(P)) + 1), cmap="magma")
ax[0].set_title(r"(a) $\log_{10}|\hat P|$ of the photograph" "\n(zero frequency at the centre)", fontsize=9)
ax[1].imshow(p_low, cmap="gray"); ax[1].set_title(f"(b) low pass: keep $|k|\\leq{radius}$ cycles per image", fontsize=9)
v = np.percentile(np.abs(p_high), 99)
ax[2].imshow(p_high, cmap="gray", vmin=-v, vmax=v); ax[2].set_title(f"(c) high pass: keep $|k|>{radius}$", fontsize=9)
ax[3].imshow(gain, cmap="magma", extent=[-Ww / 2, Ww / 2, Hh / 2, -Hh / 2])
ax[3].set_title(r"(d) gain $|\hat h|$ of the Sobel filter, $4|\sin\Omega_x|(1+\cos\Omega_y)$" "\n$\\Omega_x=2\\pi k_x/W$, $\\Omega_y=2\\pi k_y/H$", fontsize=9)
ax[3].set_xlabel("$k_x$"); ax[3].set_ylabel("$k_y$")
v = np.percentile(np.abs(sobel_fft), 99)
ax[4].imshow(sobel_fft, cmap="RdBu_r", vmin=-v, vmax=v)
ax[4].set_title(f"(e) Sobel by FFT; max difference to the\ndirect cross-correlation: {np.max(np.abs(sobel_fft - sobel_direct)):.0e}", fontsize=9)
noticks(*ax)
save(fig, 10, "fourier_2d")
print(f"fourier 2d: kept fraction of coefficients {100*lowm.mean():.1f}%; Sobel FFT vs direct {np.max(np.abs(sobel_fft - sobel_direct)):.1e}")

# ================================================================ Figure: 2D responses
Ox, Oy = np.meshgrid(np.linspace(-np.pi, np.pi, 201), np.linspace(-np.pi, np.pi, 201))
resp = {r"smoothing $\frac{1}{16}(1,2,1)^T(1,2,1)$: $\cos^2(\Omega_x/2)\cos^2(\Omega_y/2)$": np.cos(Ox / 2) ** 2 * np.cos(Oy / 2) ** 2,
        r"negative Laplacian: $4-2\cos\Omega_x-2\cos\Omega_y$": 4 - 2 * np.cos(Ox) - 2 * np.cos(Oy),
        r"Sobel, vertical edges: $4|\sin\Omega_x|(1+\cos\Omega_y)$": 4 * np.abs(np.sin(Ox)) * (1 + np.cos(Oy))}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a, (n, Z) in zip(ax, resp.items()):
    im = a.imshow(Z, cmap="magma", extent=[-np.pi, np.pi, np.pi, -np.pi], origin="upper")
    a.set_title(n, fontsize=9); a.set_xlabel(r"$\Omega_x$"); a.set_ylabel(r"$\Omega_y$"); a.grid(False)
    a.set_xticks([-np.pi, 0, np.pi]); a.set_xticklabels([r"$-\pi$", "0", r"$\pi$"])
    a.set_yticks([-np.pi, 0, np.pi]); a.set_yticklabels([r"$-\pi$", "0", r"$\pi$"])
    plt.colorbar(im, ax=a, fraction=0.046)
save(fig, 10, "fourier_2d_responses")

# ================================================================ Figure: MNIST, dense against CNN
npz = os.path.join(RUN, "dense_vs_cnn.npz")
if os.path.exists(npz):
    d = np.load(npz)
    names = ["numpy mlp", "torch mlp", "keras mlp", "torch cnn", "keras cnn", "torch gap", "keras gap", "numpy cnn"]
    style = {"torch cnn": ("C0", "-", "o"), "keras cnn": ("C0", "--", "s"), "torch gap": ("C2", "-", "o"),
             "keras gap": ("C2", "--", "s"), "torch mlp": ("C3", "-", "o"), "keras mlp": ("C3", "--", "s"),
             "numpy mlp": ("C3", ":", "^"), "numpy cnn": ("C1", "-", "D")}
    label = {"numpy mlp": "NumPy dense, SGD", "torch mlp": "PyTorch dense", "keras mlp": "Keras dense",
             "torch cnn": "PyTorch CNN", "keras cnn": "Keras CNN", "torch gap": "PyTorch CNN, GAP head",
             "keras gap": "Keras CNN, GAP head", "numpy cnn": "NumPy CNN, K=8,16"}
    fig = plt.figure(figsize=(14, 7.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.0, 1.0], hspace=0.38, wspace=0.25)
    a = fig.add_subplot(gs[0, 0])
    for n_ in names:
        col, ls, mk = style[n_]; h_ = d[f"{n_}/history"]
        a.plot(h_[:, 0], h_[:, 2], ls, marker=mk, color=col, label=label[n_], ms=4)
    a.set_xlabel("epoch"); a.set_ylabel("test accuracy"); a.set_ylim(0.82, 1.0)
    a.legend(fontsize=7, loc="lower right"); a.set_title("(a) MNIST, test accuracy against epoch", fontsize=10)
    a = fig.add_subplot(gs[1, 0])
    off = {"torch cnn": (-60, -14), "keras cnn": (-60, 6), "torch mlp": (6, -10), "keras mlp": (6, 4),
           "torch gap": (6, -8), "keras gap": (6, 4), "numpy mlp": (6, -3), "numpy cnn": (6, 3)}
    for n_ in names:
        col, ls, mk = style[n_]; h_ = d[f"{n_}/history"]; npar = int(d[f"{n_}/n_params"])
        a.plot(npar, h_[-1, 2], mk, color=col, ms=8, mfc=col if "keras" not in n_ else "white")
        a.annotate(label[n_], (npar, h_[-1, 2]), textcoords="offset points", xytext=off[n_], fontsize=7)
    a.set_xscale("log"); a.set_xlabel("trainable parameters"); a.set_ylabel("final test accuracy")
    a.set_title("(b) what the parameters buy", fontsize=10)
    a = fig.add_subplot(gs[0, 1:]); a.axis("off")
    a.set_title(r"(c) the 32 first-layer $3\times3$ filters of the PyTorch network after training", fontsize=10)
    Fl = d["torch cnn/filters"]; v = np.max(np.abs(Fl))
    for q in range(32):
        b = fig.add_axes([0.42 + 0.055 * (q % 8), 0.80 - 0.085 * (q // 8), 0.045, 0.075])
        b.imshow(Fl[q], cmap="RdBu_r", vmin=-v, vmax=v); b.set_xticks([]); b.set_yticks([]); b.grid(False)
    a = fig.add_subplot(gs[1, 1:])
    pred = d["torch cnn/pred"]
    C = np.zeros((10, 10), int)
    for yt, yp in zip(yte, pred): C[yt, yp] += 1
    Coff = C.copy(); np.fill_diagonal(Coff, 0)
    a.imshow(Coff, cmap="Reds")
    for i in range(10):
        for j in range(10):
            a.text(j, i, str(C[i, j]), ha="center", va="center", fontsize=7,
                   color="white" if (i != j and Coff[i, j] > 0.6 * Coff.max()) else "black")
    a.set_xticks(range(10)); a.set_yticks(range(10)); a.set_xlabel("predicted"); a.set_ylabel("true"); a.grid(False)
    n_err = int(C.sum() - np.trace(C)); n_err_mlp = int((d["torch mlp/pred"] != yte).sum())
    a.set_title(f"(d) PyTorch CNN, test confusion matrix: {n_err} errors in 10 000 "
                f"(the PyTorch dense network: {n_err_mlp})", fontsize=9)
    fig.savefig(os.path.join(FIGDIR, "cnn_vs_dense_mnist.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIGDIR, "cnn_vs_dense_mnist.png"), bbox_inches="tight")
    plt.close(fig); print(f"  {DIRS[10]}/cnn_vs_dense_mnist.pdf")
    pairs = sorted(((Coff[i, j], i, j) for i in range(10) for j in range(10)), reverse=True)[:3]
    print("mnist: errors", {n_: int((d[f'{n_}/pred'] != yte).sum()) for n_ in names},
          "largest confusions (count, true, predicted):", pairs)
else:
    print(f"no {npz}: run mnist_dense_vs_cnn.py first for the cnn_vs_dense_mnist figure")
