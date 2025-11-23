"""
Реалізація трьох прикладів для письмової роботи:
1) FIR lowpass методом вікон (Hamming)
2) IIR highpass (Butterworth) з частотною характеристикою і полюсно-нульовою діаграмою
3) Спектральна фільтрація через FFT (ідеальна маска)
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import freqz, firwin, lfilter, sosfiltfilt, butter, sosfreqz, tf2zpk
from scipy.fft import rfft, irfft, rfftfreq
import os

plt.rcParams.update({'figure.max_open_warning': 0})

OUTDIR = "figures"
os.makedirs(OUTDIR, exist_ok=True)

# Загальні параметри (частота дискретизації)
fs = 8000.0  # Hz
nyq = fs / 2.0

# -----------------------------
# Приклад 1: FIR ФНЧ методом вікон (Hamming)
# -----------------------------
# Задача: побудувати FIR низькочастотний фільтр із граничною частотою fc
fc = 800.0  # гранична частота в Гц (пропустити до 800 Гц)
N = 51      # довжина фільтра (необхідно непарне для симетрії)
if N % 2 == 0:
    N += 1
# Використовуємо firwin (застосовує вікно Хеммінга за умовчанням в бібліотеці)
cutoff_norm = fc / nyq  # нормована частота (0..1)
h = firwin(N, cutoff=cutoff_norm, window='hamming', pass_zero='lowpass', fs=fs)
# Декілька характеристик
w, H = freqz(h, worN=2048, fs=fs)

# Вивід параметрів
print("FIR lowpass: N =", N, "fc =", fc, "Hz")

# Графіки: імпульсна характеристика та амплітудна характеристика
plt.figure(figsize=(6,4))
plt.stem(np.arange(N), h, use_line_collection=True)
plt.title("FIR: імпульсна характеристика h[n] (N={})".format(N))
plt.xlabel("n")
plt.ylabel("h[n]")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "fir_impulse.png"), dpi=200)

plt.figure(figsize=(6,4))
plt.plot(w, 20*np.log10(np.abs(H) + 1e-12))
plt.title("FIR: амплітудна характеристика |H(f)| (dB)")
plt.xlabel("Частота, Гц")
plt.ylabel("Магнітуда (dB)")
plt.ylim(-100, 5)
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "fir_freq_response.png"), dpi=200)

# -----------------------------
# Приклад 2: IIR високочастотний фільтр (Butterworth)
# -----------------------------
# Задача: спроєктувати Butterworth highpass і порівняти порядок
hp_fc = 1000.0  # гранична частота високочастотного фільтра (Hz)
wn = hp_fc / nyq  # нормована частота
orders = [2, 6]   # порівняння порядків

plt.figure(figsize=(6,4))
for order in orders:
    sos = butter(order, wn, btype='highpass', output='sos', fs=fs)
    w_i, h_i = sosfreqz(sos, worN=2048, fs=fs)
    plt.plot(w_i, 20*np.log10(np.abs(h_i)+1e-12), label=f'order={order}')
plt.title("IIR Butterworth highpass: порівняння порядків")
plt.xlabel("Частота, Гц")
plt.ylabel("Магнітуда (dB)")
plt.ylim(-80, 5)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "iir_butter_orders.png"), dpi=200)

# Візуалізація полюсів і нулів для одного з фільтрів (order=4 уточнення)
order_plot = 4
sos_plot = butter(order_plot, wn, btype='highpass', output='sos', fs=fs)
# Перетворимо SOS у TF (b,a) — просте наближення: поберемо перший каскад для ілюстрації
# Але коректніше отримати полюси-нулі з tf2zpk через передачу b,a; скористаємося SOS->zpk вручну:
# Об'єднуємо всю SOS у полюси/нули: перетворимо кожен каскад у tf і помножимо поліноми
from scipy.signal import sos2tf
b_all, a_all = sos2tf(sos_plot)
z, p, k = tf2zpk(b_all, a_all)
plt.figure(figsize=(5,5))
plt.scatter(np.real(z), np.imag(z), marker='o', facecolors='none', edgecolors='C0', label='Zeros')
plt.scatter(np.real(p), np.imag(p), marker='x', color='C1', label='Poles')
# одиничне коло
theta = np.linspace(0, 2*np.pi, 400)
plt.plot(np.cos(theta), np.sin(theta), 'k--', linewidth=0.8)
plt.title(f'IIR (Butterworth) pole-zero plot (order={order_plot})')
plt.xlabel('Re(z)')
plt.ylabel('Im(z)')
plt.axis('equal')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "iir_pole_zero.png"), dpi=200)

print("IIR Butterworth: hp_fc =", hp_fc, "Hz; orders:", orders)

# -----------------------------
# Приклад 3: спектральна фільтрація через FFT
# -----------------------------
# Створимо тестовий сигнал: суміш синусоїд + білий шум
T = 1.0  # секунда
t = np.arange(0, T, 1/fs)
# Складові: 300 Hz (низька), 1500 Hz (висока)
x = 1.0*np.sin(2*np.pi*300*t) + 0.6*np.sin(2*np.pi*1500*t) + 0.5*np.random.randn(t.size)
# FFT
X = rfft(x)
freqs = rfftfreq(x.size, 1/fs)
# Ідеальна маска ФНЧ: пропускаємо до 800 Гц
mask_cut = 800.0
mask = (freqs <= mask_cut).astype(float)
# Плавна маска (необов'язково) — з невеликим перехідним вікном для зменшення артефактів
trans_band = 50.0  # Hz ширина переходу
mask_smooth = np.ones_like(mask)
low = mask_cut - trans_band
high = mask_cut + trans_band
# плавний перехід cos-усікання
idx = np.logical_and(freqs > low, freqs < high)
mask_smooth[freqs > high] = 0.0
mask_smooth[idx] = 0.5*(1 + np.cos(np.pi*(freqs[idx]-low)/ (2*trans_band)))  # плавніше
Y_ideal = X * mask
Y_smooth = X * mask_smooth
# Зворотний перетворення
y_ideal = irfft(Y_ideal, n=x.size)
y_smooth = irfft(Y_smooth, n=x.size)

# Графіки: спектри до/після і часові сигнали
plt.figure(figsize=(8,5))
plt.subplot(2,1,1)
plt.plot(t, x, linewidth=0.6)
plt.title("Тимчасовий сигнал: оригінал")
plt.xlabel("Час, с")
plt.xlim(0, 0.05)  # показуємо лише перші 50 ms для деталізації
plt.grid(True)

plt.subplot(2,1,2)
plt.plot(t, y_smooth, color='C1', linewidth=0.6)
plt.title("Після спектральної фільтрації (плавна маска)")
plt.xlabel("Час, с")
plt.xlim(0, 0.05)
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "spectral_time_domain.png"), dpi=200)

plt.figure(figsize=(6,4))
plt.semilogy(freqs, np.abs(X), label='original')
plt.semilogy(freqs, np.abs(Y_smooth), label='after smooth mask')
plt.title("Спектри (амплітуда) до/після спектральної фільтрації")
plt.xlabel("Частота, Гц")
plt.ylabel("Амплітуда (лог шкала)")
plt.xlim(0, fs/2)
plt.legend()
plt.grid(True, which='both')
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "spectral_freq_domain.png"), dpi=200)

# Візуалізація масок
plt.figure(figsize=(6,3))
plt.plot(freqs, mask, label='ideal mask')
plt.plot(freqs, mask_smooth, label='smooth mask')
plt.axvline(mask_cut, color='k', linestyle='--', linewidth=0.6)
plt.title("Передавальна функція (маски) у дискретних частотах")
plt.xlabel("Частота, Гц")
plt.ylabel("Gain")
plt.xlim(0, fs/2)
plt.ylim(-0.1, 1.1)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "spectral_masks.png"), dpi=200)

print("Spectral filtering: mask_cut =", mask_cut, "Hz; signal length =", x.size)

# -----------------------------
# Додатково: показати спектр тестового сигналу до/після FIR та IIR (для порівняння)
# -----------------------------
# застосуємо FIR (побудований раніше) до x і порівняємо
y_fir = lfilter(h, [1.0], x)
# застосуємо IIR highpass (order=4) як приклад
sos_hp = butter(4, wn, btype='highpass', output='sos', fs=fs)
y_iir = sosfiltfilt(sos_hp, x)  # zero-phase (filtfilt еквівалент для SOS)

# спектри
X_orig = np.abs(rfft(x))
X_fir = np.abs(rfft(y_fir))
X_iir = np.abs(rfft(y_iir))
freqs = rfftfreq(x.size, 1/fs)

plt.figure(figsize=(7,5))
plt.plot(freqs, X_orig/np.max(X_orig), label='original')
plt.plot(freqs, X_fir/np.max(X_fir), label='FIR lowpass (designed)')
plt.plot(freqs, X_iir/np.max(X_iir), label='IIR highpass (order=4)')
plt.xlim(0, 2000)
plt.title("Порівняння спектрів (нормалізовані)")
plt.xlabel("Частота, Гц")
plt.ylabel("Нормалізована амплітуда")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "compare_spectra.png"), dpi=200)

print("Збережені графіки в папці:", OUTDIR)
plt.show()
