import queue
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog
import numpy as np
import sounddevice as sd

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from audio_worker import AudioWorker, AudioConfig
from io_utils import default_csv_name, write_csv_header, append_csv_rows, read_csv
from plot_window import slice_window

class NoiseAnalyzerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Noise Analyzer v2 — Real-time (Relative/Calibrated) + Alarm + Logging")
        self.geometry("1040x700")

        # runtime
        self.q = queue.Queue()
        self.worker = AudioWorker(self.q)

        # settings
        self.sample_rate = tk.IntVar(value=44100)
        self.block_sec = tk.DoubleVar(value=0.2)
        self.device_str = tk.StringVar(value="")
        self.window_sec = tk.IntVar(value=60)

        # calibration
        self.use_calibration = tk.BooleanVar(value=False)
        self.cal_offset = tk.DoubleVar(value=0.0)  # SPL = dBFS + offset (approx)

        # alarm
        self.alarm_enabled = tk.BooleanVar(value=True)
        self.threshold_db = tk.DoubleVar(value=-30.0)  # compares against display db (SPL if calibrated else dBFS)
        self.over_sec = tk.DoubleVar(value=0.0)
        self.alarm_state = tk.StringVar(value="—")

        # UI live
        self.live_rms = tk.StringVar(value="—")
        self.live_peak = tk.StringVar(value="—")
        self.live_maxabs = tk.StringVar(value="—")
        self.level_text = tk.StringVar(value="—")
        self.status = tk.StringVar(value="Hazır")

        # summary
        self.avg_rms = tk.StringVar(value="—")
        self.max_peak = tk.StringVar(value="—")

        # recording
        self.recording = tk.BooleanVar(value=False)
        self.csv_path = None
        self._csv_fp = None
        self._buffer_rows = []
        self._flush_every = 50

        # data
        self.t = []
        self.rms = []
        self.peak = []
        self.samples_count = 0

        # log control
        self.max_log_lines = 800

        self._build_ui()
        self._load_devices()

        self.after(100, self._poll_queue)

    # ---------- helpers ----------
    def display_unit(self):
        return "dB SPL (cal)" if self.use_calibration.get() else "dBFS (relative)"

    def to_display_db(self, dbfs: float) -> float:
        if self.use_calibration.get():
            return dbfs + float(self.cal_offset.get())
        return dbfs

    def classify(self, disp_db: float) -> str:
        # if calibrated: use SPL-ish thresholds
        if self.use_calibration.get():
            if disp_db >= 85:
                return "Tehlikeli"
            elif disp_db >= 65:
                return "Gürültülü"
            elif disp_db >= 50:
                return "Orta"
            return "Sessiz"
        # relative mode: avoid "sessiz" claim, use relative labels
        if disp_db >= -30:
            return "Yüksek (rel)"
        elif disp_db >= -45:
            return "Orta (rel)"
        return "Düşük (rel)"

    def safe_close_csv(self):
        try:
            if self._csv_fp:
                self._csv_fp.flush()
                self._csv_fp.close()
        except Exception:
            pass
        self._csv_fp = None

    # ---------- UI ----------
    def _build_ui(self):
        self._build_menu()

        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        top = ttk.Frame(root)
        top.pack(fill="x")

        ttk.Label(top, text="Input cihazı:").pack(side="left")
        self.device_combo = ttk.Combobox(top, state="readonly", width=80, textvariable=self.device_str)
        self.device_combo.pack(side="left", padx=8, fill="x", expand=True)
        ttk.Button(top, text="Yenile", command=self._load_devices).pack(side="left", padx=6)

        settings = ttk.Frame(root)
        settings.pack(fill="x", pady=10)

        ttk.Label(settings, text="Sample Rate").grid(row=0, column=0, sticky="w")
        ttk.Entry(settings, textvariable=self.sample_rate, width=10).grid(row=0, column=1, padx=6)

        ttk.Label(settings, text="Block (sn)").grid(row=0, column=2, sticky="w")
        ttk.Entry(settings, textvariable=self.block_sec, width=10).grid(row=0, column=3, padx=6)

        ttk.Label(settings, text="Window (sn)").grid(row=0, column=4, sticky="w")
        ttk.Combobox(settings, state="readonly", width=10, values=[10,30,60,120,300,600], textvariable=self.window_sec)\
            .grid(row=0, column=5, padx=6)

        self.btn_live = ttk.Button(settings, text="▶ Live Başlat", command=self.start_live)
        self.btn_live.grid(row=0, column=6, padx=10)

        self.btn_stop = ttk.Button(settings, text="■ Durdur", command=self.stop_live, state="disabled")
        self.btn_stop.grid(row=0, column=7)

        ttk.Checkbutton(settings, text="⏺ Record", variable=self.recording, command=self.toggle_record).grid(row=0, column=8, padx=10)

        nb = ttk.Notebook(root)
        nb.pack(fill="both", expand=True)

        self.tab_live = ttk.Frame(nb, padding=10)
        self.tab_plot = ttk.Frame(nb, padding=10)
        self.tab_logs = ttk.Frame(nb, padding=10)

        nb.add(self.tab_live, text="Canlı")
        nb.add(self.tab_plot, text="Grafik")
        nb.add(self.tab_logs, text="Kayıt / Log")

        self._build_live_tab()
        self._build_plot_tab()
        self._build_logs_tab()

        status_bar = ttk.Frame(self, padding=(10, 6))
        status_bar.pack(fill="x", side="bottom")
        ttk.Label(status_bar, textvariable=self.status).pack(side="left")

    def _build_menu(self):
        m = tk.Menu(self)
        self.config(menu=m)

        filem = tk.Menu(m, tearoff=0)
        filem.add_command(label="CSV Aç...", command=self.open_csv)
        filem.add_command(label="Grafiği PNG Kaydet...", command=self.save_plot_png)
        filem.add_separator()
        filem.add_command(label="Çıkış", command=self.destroy)
        m.add_cascade(label="Dosya", menu=filem)

        

        tools = tk.Menu(m, tearoff=0)
        tools.add_command(label="Kalibre Et (Şimdi)...", command=self.calibrate_now)
        m.add_cascade(label="Araçlar", menu=tools)

    def _build_live_tab(self):
        box = ttk.LabelFrame(self.tab_live, text="Canlı Ölçüm", padding=12)
        box.pack(fill="x")

        self.lbl_unit = ttk.Label(box, text=f"Birim: {self.display_unit()}")
        self.lbl_unit.grid(row=0, column=0, sticky="w", pady=(0,6), columnspan=6)

        ttk.Label(box, text="RMS:").grid(row=1, column=0, sticky="w")
        ttk.Label(box, textvariable=self.live_rms, font=("Segoe UI", 12, "bold")).grid(row=1, column=1, sticky="w", padx=8)

        ttk.Label(box, text="PEAK (dBFS):").grid(row=1, column=2, sticky="w")
        ttk.Label(box, textvariable=self.live_peak, font=("Segoe UI", 12, "bold")).grid(row=1, column=3, sticky="w", padx=8)

        ttk.Label(box, text="max(abs):").grid(row=1, column=4, sticky="w")
        ttk.Label(box, textvariable=self.live_maxabs, font=("Segoe UI", 12, "bold")).grid(row=1, column=5, sticky="w", padx=8)

        alarm = ttk.LabelFrame(self.tab_live, text="Alarm / Maruziyet", padding=12)
        alarm.pack(fill="x", pady=10)

        ttk.Checkbutton(alarm, text="Alarm aktif", variable=self.alarm_enabled).grid(row=0, column=0, sticky="w")
        ttk.Label(alarm, text="Threshold (görünen birim):").grid(row=0, column=1, sticky="w", padx=(10,0))
        ttk.Entry(alarm, textvariable=self.threshold_db, width=10).grid(row=0, column=2, padx=6)

        ttk.Label(alarm, text="Durum:").grid(row=0, column=3, sticky="w", padx=(10,0))
        ttk.Label(alarm, textvariable=self.alarm_state, font=("Segoe UI", 11, "bold")).grid(row=0, column=4, sticky="w", padx=6)

        ttk.Label(alarm, text="Aşım süresi (sn):").grid(row=1, column=0, sticky="w", pady=(8,0))
        self.lbl_over = ttk.Label(alarm, textvariable=self.over_sec, font=("Segoe UI", 11, "bold"))
        self.lbl_over.grid(row=1, column=1, sticky="w", pady=(8,0))

        cal = ttk.LabelFrame(self.tab_live, text="Kalibrasyon", padding=12)
        cal.pack(fill="x", pady=10)

        ttk.Checkbutton(cal, text="Calibrated modu (SPL approx)", variable=self.use_calibration, command=self._refresh_unit_label)\
            .grid(row=0, column=0, sticky="w")
        ttk.Label(cal, text="Offset (dB):").grid(row=0, column=1, sticky="w", padx=(10,0))
        ttk.Entry(cal, textvariable=self.cal_offset, width=10).grid(row=0, column=2, padx=6)
        ttk.Button(cal, text="Şimdi Kalibre Et…", command=self.calibrate_now).grid(row=0, column=3, padx=10)

        sum_box = ttk.LabelFrame(self.tab_live, text="Özet", padding=12)
        sum_box.pack(fill="x", pady=10)

        ttk.Label(sum_box, text="Average RMS (dBFS):").grid(row=0, column=0, sticky="w")
        ttk.Label(sum_box, textvariable=self.avg_rms, font=("Segoe UI", 11, "bold")).grid(row=0, column=1, sticky="w", padx=8)

        ttk.Label(sum_box, text="Max PEAK (dBFS):").grid(row=0, column=2, sticky="w")
        ttk.Label(sum_box, textvariable=self.max_peak, font=("Segoe UI", 11, "bold")).grid(row=0, column=3, sticky="w", padx=8)

        ttk.Label(sum_box, text="Sınıf:").grid(row=1, column=0, sticky="w", pady=(8,0))
        ttk.Label(sum_box, textvariable=self.level_text, font=("Segoe UI", 11, "bold")).grid(row=1, column=1, sticky="w", padx=8, pady=(8,0))

    def _build_plot_tab(self):
        self.fig = Figure(figsize=(7.8, 4.8), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("Noise Levels (Windowed)")
        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel("Level (dBFS)")

        (self.line_rms,) = self.ax.plot([], [], label="RMS (display)")
        (self.line_peak,) = self.ax.plot([], [], label="PEAK (dBFS)")
        self.ax.legend()

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.tab_plot)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self.toolbar = NavigationToolbar2Tk(self.canvas, self.tab_plot)
        self.toolbar.update()

        controls = ttk.Frame(self.tab_plot)
        controls.pack(fill="x", pady=6)

        ttk.Button(controls, text="Grafiği Sıfırla", command=self.reset_plot_view).pack(side="left")
        ttk.Button(controls, text="PNG Kaydet", command=self.save_plot_png).pack(side="left", padx=8)

        self.chk_autoscale = tk.BooleanVar(value=True)
        ttk.Checkbutton(controls, text="Auto-scale", variable=self.chk_autoscale).pack(side="left", padx=8)

        ttk.Label(controls, text="Y ekseni min/max:").pack(side="left", padx=8)
        self.ymin = tk.IntVar(value=-90)
        self.ymax = tk.IntVar(value=10)
        ttk.Entry(controls, textvariable=self.ymin, width=6).pack(side="left")
        ttk.Entry(controls, textvariable=self.ymax, width=6).pack(side="left", padx=(6, 0))
        ttk.Button(controls, text="Uygula", command=self.apply_y_limits).pack(side="left", padx=8)

    def _build_logs_tab(self):
        box = ttk.LabelFrame(self.tab_logs, text="Log", padding=10)
        box.pack(fill="both", expand=True)

        self.log = tk.Text(box, height=12)
        self.log.pack(fill="both", expand=True)

        bottom = ttk.Frame(self.tab_logs)
        bottom.pack(fill="x", pady=8)

        ttk.Button(bottom, text="CSV Aç...", command=self.open_csv).pack(side="left")
        ttk.Button(bottom, text="Kayıt Yolunu Göster", command=self.show_csv_path).pack(side="left", padx=8)

    # ---------- devices ----------
    def _load_devices(self):
        devices = sd.query_devices()
        inputs = []
        for i, d in enumerate(devices):
            if d.get("max_input_channels", 0) > 0:
                inputs.append(f"{i} — {d['name']}")
        if not inputs:
            messagebox.showerror("Hata", "Input cihazı bulunamadı.")
            return
        self.device_combo["values"] = inputs

        default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else None
        sel = 0
        if default_in is not None:
            for idx, item in enumerate(inputs):
                if item.startswith(f"{default_in} —"):
                    sel = idx
                    break
        self.device_combo.current(sel)
        self.status.set("Cihazlar yüklendi.")

    def _selected_device_index(self) -> int:
        txt = self.device_combo.get()
        return int(txt.split("—")[0].strip())

    # ---------- controls ----------
    def start_live(self):
        if self.worker.running:
            return
        if self.device_combo.current() == -1:
            messagebox.showerror("Hata", "Lütfen bir input cihazı seç.")
            return

        try:
            sr = int(self.sample_rate.get())
            block_sec = float(self.block_sec.get())
            if sr <= 0 or block_sec <= 0:
                raise ValueError
        except Exception:
            messagebox.showerror("Hata", "Sample rate / block değerlerini kontrol et.")
            return

        # reset runtime stats
        self.t.clear(); self.rms.clear(); self.peak.clear()
        self.samples_count = 0
        self.over_sec.set(0.0)
        self.alarm_state.set("—")
        self.avg_rms.set("—"); self.max_peak.set("—")
        self.log.delete("1.0", "end")
        self._refresh_unit_label()
        self._refresh_plot()

        cfg = AudioConfig(device=self._selected_device_index(), sample_rate=sr, block_sec=block_sec)
        self.worker.start(cfg)

        self.btn_live.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.status.set("Live başladı. (İstersen Record aç)")

    def stop_live(self):
        if not self.worker.running:
            return
        self.worker.stop()
        self.status.set("Durduruluyor…")

    def toggle_record(self):
        # turning ON: ask path and open file
        if self.recording.get():
            if self._csv_fp:
                return
            default_name = default_csv_name()
            path = filedialog.asksaveasfilename(
                title="CSV kaydet",
                defaultextension=".csv",
                initialfile=default_name,
                filetypes=[("CSV files", "*.csv")],
            )
            if not path:
                self.recording.set(False)
                return

            try:
                self.csv_path = path
                self._csv_fp = open(self.csv_path, "w", newline="", encoding="utf-8")
                write_csv_header(self._csv_fp)
                self._buffer_rows.clear()
                self.status.set(f"Kayıt açık. CSV: {self.csv_path}")
            except Exception as e:
                self.recording.set(False)
                self.safe_close_csv()
                messagebox.showerror("Hata", f"CSV açılamadı: {e}")
        else:
            # turning OFF: flush & close
            if self._csv_fp:
                try:
                    if self._buffer_rows:
                        append_csv_rows(self._csv_fp, self._buffer_rows)
                        self._buffer_rows.clear()
                    self.safe_close_csv()
                    self.status.set("Kayıt kapandı.")
                except Exception:
                    self.safe_close_csv()

    def calibrate_now(self):
        # user enters reference SPL; we use last RMS dBFS to compute offset
        if not self.rms:
            messagebox.showinfo("Bilgi", "Önce Live başlatıp birkaç saniye ölçüm al.")
            return
        s = simpledialog.askstring("Kalibrasyon", "Referans dB SPL değeri (örn 65):")
        if not s:
            return
        try:
            ref = float(s)
        except Exception:
            messagebox.showerror("Hata", "Geçersiz sayı.")
            return

        current_dbfs = self.rms[-1]
        self.cal_offset.set(ref - current_dbfs)
        self.use_calibration.set(True)
        self._refresh_unit_label()
        self.status.set(f"Kalibrasyon aktif. Offset: {self.cal_offset.get():.2f} dB")

    def _refresh_unit_label(self):
        self.lbl_unit.configure(text=f"Birim: {self.display_unit()}  (Offset: {self.cal_offset.get():.2f} dB)")
        # y-label update
        self.ax.set_ylabel(f"Level ({self.display_unit()} / PEAK dBFS)")
        self.canvas.draw_idle()

    # ---------- queue loop ----------
    def _poll_queue(self):
        updated_plot = False
        try:
            while True:
                kind, payload = self.q.get_nowait()

                if kind == "sample":
                    tsec, r_dbfs, p_dbfs, mx, ov = payload

                    # store base data (dbfs)
                    self.t.append(tsec)
                    self.rms.append(r_dbfs)
                    self.peak.append(p_dbfs)
                    self.samples_count += 1

                    disp_r = self.to_display_db(r_dbfs)

                    # dt for exposure
                    if len(self.t) >= 2:
                        dt = self.t[-1] - self.t[-2]
                    else:
                        dt = float(self.block_sec.get())

                    # alarm exposure
                    thr = float(self.threshold_db.get())
                    if self.alarm_enabled.get() and disp_r >= thr:
                        self.over_sec.set(self.over_sec.get() + dt)
                        self.alarm_state.set("AŞILDI")
                    else:
                        self.alarm_state.set("Normal")

                    # UI
                    self.live_rms.set(f"{disp_r:.2f}  ({self.display_unit()})")
                    self.live_peak.set(f"{p_dbfs:.2f}")
                    self.live_maxabs.set(f"{mx:.6f}")
                    self.level_text.set(self.classify(disp_r))

                    # log text (limit)
                    self.log.insert("end", f"t={tsec:6.2f}s  RMS={disp_r:7.2f}  PEAK={p_dbfs:7.2f}  mx={mx:.6f}  ov={ov}\n")
                    self.log.see("end")
                    lines = int(self.log.index("end-1c").split(".")[0])
                    if lines > self.max_log_lines:
                        self.log.delete("1.0", "200.0")

                    # recording buffer
                    if self.recording.get() and self._csv_fp:
                        self._buffer_rows.append([tsec, r_dbfs, p_dbfs, mx, ov])
                        if len(self._buffer_rows) >= self._flush_every:
                            append_csv_rows(self._csv_fp, self._buffer_rows)
                            self._buffer_rows.clear()
                            self._csv_fp.flush()

                    # summary compute periodically
                    if self.samples_count % 20 == 0:
                        self._compute_summary()

                    updated_plot = True

                elif kind == "error":
                    self.status.set(f"Hata: {payload}")
                    messagebox.showerror("Hata", payload)
                    self.btn_live.configure(state="normal")
                    self.btn_stop.configure(state="disabled")
                    self.recording.set(False)
                    self.toggle_record()  # close file if any

                elif kind == "stopped":
                    self.status.set("Live durdu.")
                    self.btn_live.configure(state="normal")
                    self.btn_stop.configure(state="disabled")
                    # close recording if open
                    if self._csv_fp:
                        if self._buffer_rows:
                            append_csv_rows(self._csv_fp, self._buffer_rows)
                            self._buffer_rows.clear()
                        self.safe_close_csv()

        except queue.Empty:
            pass

        if updated_plot:
            self._refresh_plot()

        self.after(120, self._poll_queue)

    def _compute_summary(self):
        if not self.rms:
            return
        self.avg_rms.set(f"{float(np.mean(self.rms)):.2f} dBFS")
        self.max_peak.set(f"{float(np.max(self.peak)):.2f} dBFS")

    # ---------- plot ----------
    def _refresh_plot(self):
        if not self.t:
            self.canvas.draw_idle()
            return

        win = int(self.window_sec.get())
        tt, rr, pp, t_start, t_end = slice_window(self.t, self.rms, self.peak, win)

        # display RMS on plot as "display" (calibrated shifts)
        rr_disp = [self.to_display_db(x) for x in rr]

        self.line_rms.set_data(tt, rr_disp)
        self.line_peak.set_data(tt, pp)

        self.ax.set_xlim(t_start, max(t_start + 1, t_end))

        if self.chk_autoscale.get() and rr_disp and pp:
            ymin = min(min(rr_disp), min(pp)) - 5
            ymax = max(max(rr_disp), max(pp)) + 5
            self.ax.set_ylim(max(-120, ymin), min(120, ymax))
        else:
            self.apply_y_limits(redraw=False)

        self.canvas.draw_idle()

    def reset_plot_view(self):
        self.chk_autoscale.set(True)
        self.ax.relim()
        self.ax.autoscale_view()
        self.canvas.draw_idle()

    def apply_y_limits(self, redraw=True):
        try:
            ymin = int(self.ymin.get())
            ymax = int(self.ymax.get())
            if ymin >= ymax:
                raise ValueError
            self.ax.set_ylim(ymin, ymax)
            if redraw:
                self.canvas.draw_idle()
        except Exception:
            messagebox.showerror("Hata", "Y limitleri geçersiz (min < max olmalı).")

    def save_plot_png(self):
        path = filedialog.asksaveasfilename(
            title="Grafiği kaydet",
            defaultextension=".png",
            filetypes=[("PNG", "*.png")],
            initialfile="plot.png",
        )
        if not path:
            return
        self.fig.savefig(path, dpi=150)
        self.status.set(f"PNG kaydedildi: {path}")

    # ---------- csv open ----------
    def open_csv(self):
        path = filedialog.askopenfilename(
            title="CSV seç",
            filetypes=[("CSV files", "*.csv")],
        )
        if not path:
            return
        try:
            t, rms, peak = read_csv(path)
            self.t = t
            self.rms = rms
            self.peak = peak
            self._compute_summary()
            self._refresh_plot()
            self.status.set(f"CSV yüklendi: {path}")
        except Exception as e:
            messagebox.showerror("Hata", f"CSV okunamadı: {e}")

    def show_csv_path(self):
        if not self.csv_path:
            messagebox.showinfo("Bilgi", "Henüz CSV yolu yok.")
            return
        messagebox.showinfo("CSV", self.csv_path)



    def destroy(self):
        try:
            self.worker.stop()
        except Exception:
            pass
        try:
            if self._csv_fp:
                if self._buffer_rows:
                    append_csv_rows(self._csv_fp, self._buffer_rows)
                    self._buffer_rows.clear()
                self.safe_close_csv()
        except Exception:
            pass
        super().destroy()

if __name__ == "__main__":
    NoiseAnalyzerApp().mainloop()
