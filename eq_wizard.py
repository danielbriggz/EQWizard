import os
import io
import re
import sys
import platform
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import soundfile as sf
import subprocess
import struct
import typer
import questionary
from rich.console import Console, Group
from rich.panel import Panel
from rich.tree import Tree
from rich.align import Align
from rich.table import Table
from rich import box

# --- SILENCE DEPRECATION & AUDIOREAD WARNINGS ---

# Force UTF-8 output encoding for Windows console (fixes emoji/Unicode in compiled exe)
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import static_ffmpeg
static_ffmpeg.add_paths()

app = typer.Typer(rich_markup_mode="rich")
console = Console()

if getattr(sys, 'frozen', False):
    EXE_BASE_DIR = Path(sys.executable).parent
else:
    EXE_BASE_DIR = Path(__file__).parent

# Workspace always lives in Documents regardless of where the exe is installed
BASE_DIR = Path.home() / "Documents" / "EQ Wizard"
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"

# ────────────────────────────────────────────────────────────────────────
# --- AUDIO PROCESSING CONFIGURATION CONSTANTS ---
# ────────────────────────────────────────────────────────────────────────
SAMPLE_RATE = 44100
N_FFT = 2048
HOP_LENGTH = 512
SILENCE_THRESHOLD_DB = 40    # Top dB below reference to register active human speech
CLAMP_MIN_GAIN = -9.0        # Hard maximum allowable EQ cut ceiling (dB)
CLAMP_MAX_GAIN = 6.0         # Hard maximum allowable EQ boost ceiling (dB)
SMOOTHING_WINDOW = 15        # Convolution moving average kernel size for curve interpolation
MIN_REQUIRED_DURATION = 1.0  # Absolute floor for clip duration to prevent analytical failure
AIR_TAPER_START     = 12000   # Hz — taper begins here
AIR_TAPER_END       = 20000   # Hz — taper reaches floor here
AIR_TAPER_FLOOR     = 2.0     # dB — maximum boost allowed at 20kHz

# --- GEOMETRY SPECIFICATION CONFIGURATION ---
UI_WIDTH = 80                # Restructured structural container limit
INNER_CONTENT_WIDTH = UI_WIDTH - 6  # Safely nested inside panel columns to prevent crowding

# --- CALIBRATED DIAGNOSTIC THRESHOLDS (dBFS RELATIVE DELTAS) ---
RUMBLE_THRESHOLD_DELTA = -5.0  # Triggers if sub-bass gets within 5dB of or louder than the vocal core
MUFFLE_THRESHOLD_DELTA = 25.0  # Triggers if clarity pocket is more than 25dB quieter than the core

TARGET_PROFILES = {
    "podcast": [
        (20, -24.0), (100, -2.0), (150, 1.5), (500, -2.0), 
        (3000, 2.0), (7000, -1.0), (16000, -12.0)
    ],
    "restoration": [
        (80, -30.0), (120, -3.0), (300, 0.0), (600, -4.0), 
        (2500, 1.0), (5000, -3.0), (10000, -20.0)
    ],
    "brightness": [
        (20, -24.0), (100, -4.0), (200, 0.0), (1500, -1.0), 
        (5000, 3.0), (10000, 2.5), (16000, -6.0)
    ]
}

PROFILE_DISPLAY_NAMES = {
    "podcast": "Podcast Warmth Mode",
    "restoration": "Audio Restoration Mode",
    "brightness": "Vocal Brightness Mode"
}

def initialize_workspace():
    for folder in [BASE_DIR, INPUT_DIR, OUTPUT_DIR]:
        folder.mkdir(parents=True, exist_ok=True)

def get_audacity_presets_path() -> Path:
    if platform.system() == "Windows":
        preset_path = Path(os.path.expandvars(r"%APPDATA%\audacity\Presets"))
        preset_path.mkdir(parents=True, exist_ok=True)
        return preset_path
    return None

def build_audacity_xml(frequencies, gains) -> str:
    root = ET.Element("filtercurve_en")
    for f, g in zip(frequencies, gains):
        ET.SubElement(root, "point", f=f"{float(f):.1f}", d=f"{float(g):.1f}")
    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ", level=0)
    return ET.tostring(root, encoding="utf-8").decode("utf-8")

# ────────────────────────────────────────────────────────────────────────
# --- NATIVE AUDIO PROCESSING FUNCTIONS (librosa-free replacements) ---
# ────────────────────────────────────────────────────────────────────────

def get_audio_duration(file_path: str) -> float:
    """Replaces librosa.get_duration() — reads file metadata via soundfile."""
    try:
        info = sf.info(file_path)
        return info.duration
    except Exception:
        # Fallback for compressed formats (mp3, m4a) soundfile can't read natively
        # Use ffprobe (bundled via static_ffmpeg) to extract duration
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", file_path],
            capture_output=True, text=True
        )
        return float(result.stdout.strip())


def load_audio(file_path: str, sr: int, mono: bool = True,
               offset: float = 0.0, duration: float = None) -> tuple:
    """
    Replaces librosa.load() — decodes audio via ffmpeg into raw PCM,
    then reads with soundfile. Handles mp3, m4a, wav, flac universally.
    """
    ffmpeg_cmd = [
        "ffmpeg", "-v", "error",
        "-ss", str(offset),
        "-i", file_path,
    ]
    if duration is not None:
        ffmpeg_cmd += ["-t", str(duration)]

    ffmpeg_cmd += [
        "-f", "f32le",          # 32-bit float PCM output
        "-ar", str(sr),         # Resample to target sample rate
        "-ac", "1" if mono else "2",  # Channel count
        "pipe:1"                # Stream to stdout
    ]

    result = subprocess.run(ffmpeg_cmd, capture_output=True)
    audio = np.frombuffer(result.stdout, dtype=np.float32)

    if not mono:
        audio = audio.reshape(-1, 2).T  # Shape: (channels, samples)

    return audio, sr


def effects_split(audio: np.ndarray, top_db: float,
                  frame_length: int, hop_length: int) -> np.ndarray:
    """
    Replaces librosa.effects.split() — detects non-silent intervals
    using RMS energy per frame against a dB threshold.
    """
    # Compute RMS energy per frame
    num_frames = 1 + (len(audio) - frame_length) // hop_length
    rms = np.array([
        np.sqrt(np.mean(audio[i * hop_length: i * hop_length + frame_length] ** 2))
        for i in range(num_frames)
    ])

    # Convert RMS to dB, avoid log(0)
    ref = np.max(rms) if np.max(rms) > 0 else 1.0
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-10) / ref)

    # Boolean mask of active (non-silent) frames
    active = rms_db > -top_db

    # Convert frame-level mask back to sample-level intervals
    intervals = []
    in_segment = False
    start_sample = 0
    for i, is_active in enumerate(active):
        sample_pos = i * hop_length
        if is_active and not in_segment:
            start_sample = sample_pos
            in_segment = True
        elif not is_active and in_segment:
            intervals.append([start_sample, sample_pos])
            in_segment = False
    if in_segment:
        intervals.append([start_sample, len(audio)])

    return np.array(intervals, dtype=int) if intervals else np.array([], dtype=int).reshape(0, 2)


def compute_stft_ltas(audio: np.ndarray, n_fft: int,
                      hop_length: int, sr: int) -> tuple:
    """
    Replaces librosa.stft() + librosa.amplitude_to_db() + librosa.fft_frequencies().
    Returns (ltas_db, fft_freqs) — the Long-Term Average Spectrum in dBFS.
    """
    # Build Hann window
    window = np.hanning(n_fft)

    # Frame the signal
    num_frames = 1 + (len(audio) - n_fft) // hop_length
    frames = np.array([
        audio[i * hop_length: i * hop_length + n_fft] * window
        for i in range(num_frames)
    ])

    # FFT magnitude spectrum — only positive frequencies
    magnitudes = np.abs(np.fft.rfft(frames, n=n_fft))  # Shape: (frames, n_fft//2 + 1)

    # Long-term average across all frames
    mean_magnitude = np.mean(magnitudes, axis=0)

    # Convert to dB relative to max
    ref = np.max(mean_magnitude) if np.max(mean_magnitude) > 0 else 1.0
    ltas_db = 20.0 * np.log10(np.maximum(mean_magnitude, 1e-10) / ref)

    # Frequency bin centres
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    return ltas_db, fft_freqs

def scan_workspace():
    initialize_workspace()
    valid_extensions = ('.mp3', '.m4a', '.wav', '.flac')
    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(valid_extensions)]
    
    # Text block centered via inner alignment inside the initial display group
    info_text = (
        "[bold magenta]Wizard Workspace Initialized[/bold magenta] \n\n"
        "Drop raw audio tracks into: [yellow]EQ Wizard/input/[/yellow]\n"
        "Your Audacity XML curves will generate in: [green]EQ Wizard/output/[/green]"
    )
    info_panel = Panel(
        Align.center(info_text, vertical="middle"),
        border_style="magenta",
        box=box.ROUNDED,
        width=INNER_CONTENT_WIDTH,
        expand=False
    )
    
    tree = Tree(f" [bold magenta]EQ Wizard Workspace[/bold magenta]")
    input_branch = tree.add(f" [bold yellow]input/[/bold yellow] ({len(files)} tracks found)")
    tree.add(" [bold green]output/[/bold green]")
    
    if not files:
        input_branch.add("[bold red]Empty. Drop files here and re-run.[/bold red]")
    else:
        for file in files:
            file_path = INPUT_DIR / file
            size_mb = os.path.getsize(file_path) / (1024 * 1024)
            input_branch.add(f" [green]{file}[/green] [dim]({size_mb:.1f} MB)[/dim]")
        
    initial_view = Group(
        "",
        Align.center(info_panel),
        "",
        Align.center(tree, width=INNER_CONTENT_WIDTH - 12),
        ""
    )
    console.print(Align.center(Panel(initial_view, width=UI_WIDTH, border_style="dim")))
    return files if files else None

@app.command()
def start(profile: str = typer.Option(None, "--profile", "-p", help="Optional explicit target curve profile optimization bypass: podcast, restoration, brightness")):
    """
    EQ Wizard - Acoustic Optimization Pipeline Interface
    """
    if profile is not None and profile.lower() not in TARGET_PROFILES:
        error_msg = (
            f"\n[bold red] Error: Unknown profile variant '{profile}'.[/bold red]\n"
            f"Please specify a valid targets configuration key: [yellow]{', '.join(TARGET_PROFILES.keys())}[/yellow]\n"
        )
        console.print(Align.center(error_msg, width=UI_WIDTH))
        raise typer.Exit(1)

    files = scan_workspace()
    if not files:
        console.print(Align.center(
            "\n[yellow] Drop audio files into the input folder, then re-run.[/yellow]\n",
            width=UI_WIDTH
        ))
        input("  Press Enter to exit...")
        raise typer.Exit()
    
    console.print() 
    chosen_file = questionary.select(
        "Select the track to process:",
        choices=files
    ).ask()

    if not chosen_file:
        console.print(Align.center("[bold red]No file selected. Halting Wizard.[/bold red]", width=UI_WIDTH))
        raise typer.Exit()

    file_path = INPUT_DIR / chosen_file
    
    # --- ANCHOR SCOPE DEFAULTS ---
    is_stereo = False
    clipping_pct = 0.0
    findings = []
    recommended_profile = "podcast"
    ltas = np.array([])
    fft_freqs = np.array([])
    
    # --- GLOBAL AUDIO PROCESSING SAFETY PERIMETER ---
    try:
        # A. TIMELINE SPLICING & INGESTION BLOCK
        with console.status("[bold magenta]Slicing timeline and verifying codecs...[/bold magenta]", spinner="bouncingBar"):
            total_duration = get_audio_duration(str(file_path))

            if total_duration < MIN_REQUIRED_DURATION:
                raise ValueError(f"Track length ({total_duration:.2f}s) is below analytical floor ({MIN_REQUIRED_DURATION}s).")

            probe_clip, _ = load_audio(str(file_path), sr=SAMPLE_RATE, mono=False, duration=0.1)
            is_stereo = probe_clip.ndim > 1 and probe_clip.shape[0] > 1

            if total_duration > 90:
                timeline_slice_anchors = np.linspace(0, total_duration - 9, num=10)
                segments = []
                for start_time in timeline_slice_anchors:
                    seg, _ = load_audio(str(file_path), sr=SAMPLE_RATE, mono=True,
                                        offset=start_time, duration=9)
                    segments.append(seg)
                audio_data = np.concatenate(segments)
            else:
                audio_data, _ = load_audio(str(file_path), sr=SAMPLE_RATE, mono=True)

        # B. CLIPPING VERIFICATION MATRIX
        clipping_samples = np.sum(np.abs(audio_data) >= 0.99)
        clipping_pct = (clipping_samples / len(audio_data)) * 100

        # C. SPECTRAL ANALYSIS & SPEECH DETECTION RUNTIME
        with console.status("[bold magenta]Running vectorized FFT mapping (LTAS)...[/bold magenta]", spinner="bouncingBar"):
            speech_activity_intervals = effects_split(
                audio_data,
                top_db=SILENCE_THRESHOLD_DB,
                frame_length=N_FFT,
                hop_length=HOP_LENGTH
            )

            if len(speech_activity_intervals) == 0:
                raise ValueError("No active human speech frames detected. Verify input file is not dead silence.")

            voiced_frames = np.concatenate([audio_data[start:end] for start, end in speech_activity_intervals])

            ltas, fft_freqs = compute_stft_ltas(voiced_frames, n_fft=N_FFT,
                                                hop_length=HOP_LENGTH, sr=SAMPLE_RATE)

        # D. DIAGNOSTIC MATRIX EVALUATION BLOCK
        sub_bass_mask = fft_freqs < 80                  
        vocal_core_mask = (fft_freqs >= 200) & (fft_freqs <= 1000) 
        presence_mask = (fft_freqs >= 2000) & (fft_freqs <= 6000)  
        
        sub_bass_energy = np.mean(ltas[sub_bass_mask]) if np.any(sub_bass_mask) else -100
        vocal_core_energy = np.mean(ltas[vocal_core_mask]) if np.any(vocal_core_mask) else -100
        # presence_energy = np.mean(ltas[presence_mask]) if np.any(presence_mask) else -100
        
        rumble_delta = sub_bass_energy - vocal_core_energy
        muffle_delta = vocal_core_energy - (np.mean(ltas[presence_mask]) if np.any(presence_mask) else -100)
        
        if is_stereo:
            findings.append("ℹ [bold cyan]Multi-Channel Source:[/bold cyan] Stereo baseline downmix applied.")
        
        if rumble_delta > RUMBLE_THRESHOLD_DELTA:
            findings.append(f" [bold red]Low-End Rumble:[/bold red] Sub-bass energy high ({rumble_delta:+.1f} dB relative to core).")
        if muffle_delta > MUFFLE_THRESHOLD_DELTA:
            findings.append(f" [bold yellow]Muffled Highs:[/bold yellow] Presence loss detected ({muffle_delta:.1f} dB drop below core).")
            
        if rumble_delta > RUMBLE_THRESHOLD_DELTA:
            recommended_profile = "restoration"
        elif muffle_delta > MUFFLE_THRESHOLD_DELTA:
            recommended_profile = "brightness"
        
        if not findings or (len(findings) == 1 and is_stereo):
            findings.append(" Frequency response allocation is clean and well-balanced.")

    except Exception as err:
        processing_error = Panel(
            Align.center(
                f"[bold red] Pipeline Processing Failure[/bold red]\n\n"
                f"Reason: [dim]{str(err)}[/dim]\n\n"
                f"[yellow]Troubleshooting:[/yellow]\n"
                f"• Verify that the file is an uncorrupted audio track.\n"
                f"• Ensure track contains vocal frequencies (not pure silence)."
            ),
            border_style="red",
            width=UI_WIDTH
        )
        console.print(Align.center(processing_error, width=UI_WIDTH))
        raise typer.Exit(1)

    # ────────────────────────────────────────────────────────────────────────
    # --- DIAGNOSTIC PANEL LAYER ---
    # ────────────────────────────────────────────────────────────────────────
    report_lines = [""] # Padding line
    for line in findings:
        report_lines.append(Align.center(line))
    report_lines.append("")
    report_lines.append(Align.center(f" Wizard Choice: [bold magenta]{PROFILE_DISPLAY_NAMES[recommended_profile]}[/bold magenta]"))
    report_lines.append("") # Bottom padding
    
    report_panel = Panel(
        Group(*report_lines),
        title="[bold magenta] Acoustic Diagnostic Report [/bold magenta]",
        title_align="center",
        border_style="magenta",
        width=UI_WIDTH
    )
    console.print(Align.center(report_panel, width=UI_WIDTH))
    console.print()

    if profile is None:
        profile_options = [
            questionary.Choice(title="Podcast Warmth Mode" + (" [*]" if recommended_profile == "podcast" else ""), value="podcast"),
            questionary.Choice(title="Audio Restoration Mode" + (" [*]" if recommended_profile == "restoration" else ""), value="restoration"),
            questionary.Choice(title="Vocal Brightness Mode" + (" [*]" if recommended_profile == "brightness" else ""), value="brightness"),
        ]
        default_idx = 0 if recommended_profile == "podcast" else (1 if recommended_profile == "restoration" else 2)

        selected_profile = questionary.select(
            "Select target curve configuration profile:",
            choices=profile_options,
            default=profile_options[default_idx]
        ).ask()

        if not selected_profile:
            console.print(Align.center("[bold red]No profile selected. Halting Wizard.[/bold red]", width=UI_WIDTH))
            raise typer.Exit()
        profile = selected_profile
    else:
        profile = profile.lower()

    # --- CURVE CO-DOMAIN INTERPOLATION MATCHING MATRIX ---
    target = TARGET_PROFILES[profile]
    target_freqs, target_gains = zip(*target)
    interp_target = np.interp(fft_freqs, target_freqs, target_gains)
    
    raw_delta = interp_target - ltas

    boost_peak = np.max(raw_delta) if np.max(raw_delta) > 0 else 1.0
    cut_peak = np.abs(np.min(raw_delta)) if np.min(raw_delta) < 0 else 1.0

    scaled_delta = np.where(
        raw_delta >= 0,
        raw_delta * (CLAMP_MAX_GAIN / boost_peak),
        raw_delta * (abs(CLAMP_MIN_GAIN) / cut_peak)
    )
    clamped_delta = np.clip(scaled_delta, CLAMP_MIN_GAIN, CLAMP_MAX_GAIN)

    smoothed_delta = np.convolve(clamped_delta, np.ones(SMOOTHING_WINDOW)/SMOOTHING_WINDOW, mode='same')

    export_freqs = [20, 50, 100, 200, 400, 800, 1500, 3000, 5000, 8000, 12000, 16000, 20000]
    export_gains = [float(np.interp(f, fft_freqs, smoothed_delta)) for f in export_freqs]

# Air frequency taper — cap gain above 12kHz to prevent ceiling spikes
    for i, f in enumerate(export_freqs):
        if f >= AIR_TAPER_START:
            # Linear interpolation between the gain at 12kHz and the floor at 20kHz
            t = (f - AIR_TAPER_START) / (AIR_TAPER_END - AIR_TAPER_START)
            taper_ceiling = export_gains[export_freqs.index(AIR_TAPER_START)] * (1 - t) + AIR_TAPER_FLOOR * t
            export_gains[i] = min(export_gains[i], taper_ceiling)

    # --- FILE SERIALIZATION SYSTEM ---
    safe_stem = re.sub(r'[^\w\-_. ]', '_', Path(chosen_file).stem)
    preset_title = f"Wizard_{profile.upper()}_{safe_stem}"
    xml_content = build_audacity_xml(export_freqs, export_gains)
    
    local_out_path = OUTPUT_DIR / f"{preset_title}.xml"
    if local_out_path.resolve().parent != OUTPUT_DIR.resolve():
        raise ValueError(f"Unsafe output path detected: {local_out_path}")
    local_out_path.write_text(xml_content, encoding="utf-8")
    
    audacity_folder = get_audacity_presets_path()
    injected_successfully = False
    if audacity_folder and audacity_folder.exists():
        audacity_out_path = audacity_folder / f"{preset_title}.txt"
        if audacity_out_path.resolve().parent == audacity_folder.resolve():
            audacity_out_path.write_text(xml_content, encoding="utf-8")
            injected_successfully = True

    # ────────────────────────────────────────────────────────────────────────
    # --- RIGID TRACKING SYMMETRICAL STEREO METER GRAPH ENGINE ---
    # ────────────────────────────────────────────────────────────────────────
    MAX_BLOCKS = 10
    header_visual = f"[bold red]{'Cuts (-9dB)':>10}[/bold red]│[bold cyan]{'(+6dB) Boosts':<10}[/bold cyan]"
    
    eq_table = Table(
        box=None, 
        width=INNER_CONTENT_WIDTH,
        padding=(0, 1),
        show_header=True
    )
    eq_table.add_column("Frequency", justify="right", style="dim", width=12)
    eq_table.add_column(header_visual, justify="center", width=23)
    eq_table.add_column("Gain Delta", justify="left", width=12)

    for f, g in zip(export_freqs, export_gains):
        freq_label = f"{f} Hz" if f < 1000 else f"{f/1000:.1f} kHz"
        
        if g < 0:
            num_blocks = min(int(round(abs(g) / abs(CLAMP_MIN_GAIN) * MAX_BLOCKS)), MAX_BLOCKS)
            left_side = f"[dim]{'░' * (MAX_BLOCKS - num_blocks)}[/dim][bold red]{'█' * num_blocks}[/bold red]"
            right_side = f"[dim]{'░' * MAX_BLOCKS}[/dim]"
            gain_label = f"[bold red]{g:+.1f} dB[/bold red]"
        elif g > 0:
            num_blocks = min(int(round(g / CLAMP_MAX_GAIN * MAX_BLOCKS)), MAX_BLOCKS)
            left_side = f"[dim]{'░' * MAX_BLOCKS}[/dim]"
            right_side = f"[bold cyan]{'█' * num_blocks}[/bold cyan][dim]{'░' * (MAX_BLOCKS - num_blocks)}[/dim]"
            gain_label = f"[bold green]{g:+.1f} dB[/bold green]"
        else:
            left_side = f"[dim]{'░' * MAX_BLOCKS}[/dim]"
            right_side = f"[dim]{'░' * MAX_BLOCKS}[/dim]"
            gain_label = f"[dim]0.0 dB[/dim]"
            
        center_slider = f"{left_side}│{right_side}"
        eq_table.add_row(freq_label, center_slider, gain_label)

    # ────────────────────────────────────────────────────────────────────────
    # --- COMPACT METADATA SYSTEM TABLE ---
    # ────────────────────────────────────────────────────────────────────────
    meta_table = Table(box=None, padding=(0, 1), show_header=False, width=INNER_CONTENT_WIDTH)
    meta_table.add_column("Property", style="bold white", justify="right", width=18)
    meta_table.add_column("Separator", justify="center", width=2)
    meta_table.add_column("Value", justify="left", width=34)

    track_mode = "Stereo Downmixed" if is_stereo else "Native Mono"
    clipping_status = f"[bold red][!!] High Risk ({clipping_pct:.2f}%)[/bold red]" if clipping_pct > 0.5 else f"[green][OK] Minimal ({clipping_pct:.2f}%)[/green]"

    meta_table.add_row(" Target File", ":", f"[cyan]{chosen_file}[/cyan]")
    meta_table.add_row(" Audio Image", ":", f"[dim]{track_mode}[/dim]")
    meta_table.add_row(" Profile Mode", ":", f"[magenta]{PROFILE_DISPLAY_NAMES[profile]}[/magenta]")
    meta_table.add_row(" Clipping Risk", ":", clipping_status)

    # ────────────────────────────────────────────────────────────────────────
    # --- ENCAPSULATED SYSTEM SUMMARY DASHBOARD ---
    # ────────────────────────────────────────────────────────────────────────
    dashboard_elements = [
        "", # Top breathing room
        Align.center(meta_table),
        "",
        Align.center("[bold white]Generated Correction Curve Layout[/bold white]"),
        Align.center("─" * (INNER_CONTENT_WIDTH - 4)),
        Align.center(eq_table),
        Align.center("─" * (INNER_CONTENT_WIDTH - 4)),
        "",
        Align.center(f"[bold green][OK][/bold green] Preset saved: [cyan]output/{local_out_path.name}[/cyan]")
    ]
    
    if injected_successfully:
        dashboard_elements.extend([
            Align.center(f"[bold green][OK][/bold green] Preset synced into Audacity config profiles."),
            "",
            Align.center(" [bold magenta]Quick Import Instructions[/bold magenta]"),
            Align.center("[yellow]Effects -> Filter Curve EQ -> Manage -> Presets[/yellow]"),
            "" # Bottom breathing room
        ])
    else:
        dashboard_elements.extend([
            Align.center(" [yellow][!]AppData system paths unavailable. Load preset manually via XML output.[/yellow]"),
            ""
        ])

    final_panel = Panel(
        Group(*dashboard_elements),
        title="[bold green] Optimization Complete [/bold green]",
        title_align="center",
        border_style="green",
        width=UI_WIDTH
    )
    
    console.print()
    console.print(Align.center(final_panel, width=UI_WIDTH))
    input("\n  Press Enter to exit...")

if __name__ == "__main__":
    app()