import os
import sys
import platform
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import librosa
import typer
import questionary
from rich.console import Console, Group
from rich.panel import Panel
from rich.tree import Tree
from rich.align import Align
from rich.table import Table

# --- SILENCE DEPRECATION & AUDIOREAD WARNINGS ---
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import static_ffmpeg
static_ffmpeg.add_paths()

app = typer.Typer(rich_markup_mode="rich")
console = Console()

if getattr(sys, 'frozen', False):
    EXE_BASE_DIR = Path(sys.executable).parent
else:
    EXE_BASE_DIR = Path(__file__).parent

BASE_DIR = EXE_BASE_DIR / "EQ Wizard"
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
UI_WIDTH = 80                # Fixed layout bounding width for terminal rendering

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

def scan_workspace():
    initialize_workspace()
    valid_extensions = ('.mp3', '.m4a', '.wav', '.flac')
    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(valid_extensions)]
    
    header_panel = Panel(
        "[bold magenta]Wizard Workspace Initialized[/bold magenta] 🧙‍♂️✨\n"
        "Drop raw audio tracks into [yellow]EQ Wizard/input/[/yellow]\n"
        "Your Audacity XML curves will automatically generate in [green]EQ Wizard/output/[/green]",
        border_style="magenta",
        width=UI_WIDTH
    )
    
    tree = Tree(f"📁 [bold magenta]EQ Wizard/[/bold magenta]")
    input_branch = tree.add(f"📥 [bold yellow]input/[/bold yellow] ({len(files)} tracks found)")
    tree.add("📤 [bold green]output/[/bold green]")
    
    if not files:
        input_branch.add("[bold red]Empty. Add single-voice tracks to continue.[/bold red]")
        console.print(Align.center(Group(header_panel, tree), width=UI_WIDTH))
        return None

    for file in files:
        file_path = INPUT_DIR / file
        size_mb = os.path.getsize(file_path) / (1024 * 1024)
        input_branch.add(f"📄 [green]{file}[/green] [dim]({size_mb:.1f} MB)[/dim]")
        
    console.print(Align.center(Group(header_panel, tree), width=UI_WIDTH))
    return files

@app.command()
def start(profile: str = typer.Option(None, "--profile", "-p", help="Optional explicit target curve profile optimization bypass: podcast, restoration, brightness")):
    """
    EQ Wizard - Acoustic Optimization Pipeline Interface
    """
    if profile is not None and profile.lower() not in TARGET_PROFILES:
        error_msg = (
            f"\n[bold red]❌ Error: Unknown profile variant '{profile}'.[/bold red]\n"
            f"Please specify a valid targets configuration key: [yellow]{', '.join(TARGET_PROFILES.keys())}[/yellow]\n"
        )
        console.print(Align.center(error_msg, width=UI_WIDTH))
        raise typer.Exit(1)

    files = scan_workspace()
    if not files:
        standby_msg = "\n[yellow]💡 Standing by. Place an audio file in the input directory and re-run.[/yellow]\n"
        console.print(Align.center(standby_msg, width=UI_WIDTH))
        raise typer.Exit()
        
    note_msg = "\n[dim]ℹ Note: To ensure accurate wizardry, make sure tracks contain a single voice.[/dim]\n"
    console.print(Align.center(note_msg, width=UI_WIDTH))
    
    chosen_file = questionary.select(
        "Select the track to process (Use Arrow Keys, press Enter):",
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
            total_duration = librosa.get_duration(path=str(file_path))
            
            if total_duration < MIN_REQUIRED_DURATION:
                raise ValueError(f"Track length ({total_duration:.2f}s) is below analytical floor ({MIN_REQUIRED_DURATION}s).")
            
            probe_clip, _ = librosa.load(str(file_path), sr=SAMPLE_RATE, mono=False, duration=0.1)
            is_stereo = probe_clip.ndim > 1 and probe_clip.shape[0] > 1
            
            if total_duration > 90:
                timeline_slice_anchors = np.linspace(0, total_duration - 9, num=10)
                segments = []
                for start_time in timeline_slice_anchors:
                    seg, _ = librosa.load(str(file_path), sr=SAMPLE_RATE, mono=True, offset=start_time, duration=9)
                    segments.append(seg)
                audio_data = np.concatenate(segments)
            else:
                audio_data, _ = librosa.load(str(file_path), sr=SAMPLE_RATE, mono=True)

        # B. CLIPPING VERIFICATION MATRIX
        clipping_samples = np.sum(np.abs(audio_data) >= 0.99)
        clipping_pct = (clipping_samples / len(audio_data)) * 100

        # C. SPECTRAL ANALYSIS & SPEECH DETECTION RUNTIME
        with console.status("[bold magenta]Running vectorized FFT mapping (LTAS)...[/bold magenta]", spinner="bouncingBar"):
            speech_activity_intervals = librosa.effects.split(
                audio_data, 
                top_db=SILENCE_THRESHOLD_DB, 
                frame_length=N_FFT, 
                hop_length=HOP_LENGTH
            )
            
            if len(speech_activity_intervals) == 0:
                raise ValueError("No active human speech frames detected. Verify input file is not dead silence.")
                
            voiced_frames = np.concatenate([audio_data[start:end] for start, end in speech_activity_intervals])
                
            stft = np.abs(librosa.stft(voiced_frames, n_fft=N_FFT, hop_length=HOP_LENGTH))
            ltas = librosa.amplitude_to_db(np.mean(stft, axis=1), ref=np.max)
            fft_freqs = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=N_FFT)

        # D. DIAGNOSTIC MATRIX EVALUATION BLOCK
        sub_bass_mask = fft_freqs < 80                  
        vocal_core_mask = (fft_freqs >= 200) & (fft_freqs <= 1000) 
        presence_mask = (fft_freqs >= 2000) & (fft_freqs <= 6000)  
        
        sub_bass_energy = np.mean(ltas[sub_bass_mask]) if np.any(sub_bass_mask) else -100
        vocal_core_energy = np.mean(ltas[vocal_core_mask]) if np.any(vocal_core_mask) else -100
        presence_energy = np.mean(ltas[presence_mask]) if np.any(presence_mask) else -100
        
        rumble_delta = sub_bass_energy - vocal_core_energy
        muffle_delta = vocal_core_energy - presence_energy
        
        if is_stereo:
            findings.append("ℹ️ [bold cyan]Multi-Channel Source:[/bold cyan] Stereo imagery detected. Safely summed left/right nodes to flat mono baseline.")
        
        if rumble_delta > RUMBLE_THRESHOLD_DELTA:
            findings.append(f"⚠️ [bold red]Low-End Rumble Detected:[/bold red] Sub-bass energy is dangerously high ({rumble_delta:+.1f} dB relative to vocal core).")
        if muffle_delta > MUFFLE_THRESHOLD_DELTA:
            findings.append(f"⚠️ [bold yellow]Muffled Highs Detected:[/bold yellow] Significant presence and articulation loss ({muffle_delta:.1f} dB drop below core).")
            
        if rumble_delta > RUMBLE_THRESHOLD_DELTA:
            recommended_profile = "restoration"
        elif muffle_delta > MUFFLE_THRESHOLD_DELTA:
            recommended_profile = "brightness"
        
        if not findings or (len(findings) == 1 and is_stereo):
            findings.append("✅ No severe acoustic environmental issues found. Frequency spread is balanced.")

    except Exception as err:
        processing_error = Panel(
            f"[bold red]❌ Pipeline Processing Failure[/bold red]\n\n"
            f"The core audio engine encountered a critical error while evaluating [yellow]{chosen_file}[/yellow].\n"
            f"Reason: [dim]{str(err)}[/dim]\n\n"
            f"[yellow]Troubleshooting Actions:[/yellow]\n"
            f"• Ensure the container file is uncorrupted and has a valid data frame schema.\n"
            f"• Verify that the audio contains audible talking segments (not purely dead ambient silence).\n"
            f"• Check that your local sound device/codec bindings are completely free.",
            border_style="red",
            width=UI_WIDTH
        )
        console.print(Align.center(processing_error, width=UI_WIDTH))
        raise typer.Exit(1)

    # --- PRESENTATION & INTERACTIVE MENU LAYERS ---
    rec_box = ["", f"📋 [bold]Acoustic Diagnostic Report for {chosen_file}:[/bold]"]
    for finding in findings:
        rec_box.append(f"  {finding}")
    rec_box.append(f"  Wizard Recommended Profile: [bold magenta]{PROFILE_DISPLAY_NAMES[recommended_profile]}[/bold magenta]")
    rec_box.append("")
    
    console.print(Align.center(Group(*rec_box), width=UI_WIDTH))

    if profile is None:
        profile_options = [
            questionary.Choice(
                title=f"Podcast Warmth Mode" + (" 🌟 (Wizard Choice)" if recommended_profile == "podcast" else ""), 
                value="podcast"
            ),
            questionary.Choice(
                title=f"Audio Restoration Mode" + (" 🌟 (Wizard Choice)" if recommended_profile == "restoration" else ""), 
                value="restoration"
            ),
            questionary.Choice(
                title=f"Vocal Brightness Mode" + (" 🌟 (Wizard Choice)" if recommended_profile == "brightness" else ""), 
                value="brightness"
            ),
        ]

        default_idx = 0 if recommended_profile == "podcast" else (1 if recommended_profile == "restoration" else 2)

        selected_profile = questionary.select(
            "Review recommendations and select your target curve profile:",
            choices=profile_options,
            default=profile_options[default_idx]
        ).ask()

        if not selected_profile:
            console.print(Align.center("[bold red]No profile selected. Halting Wizard.[/bold red]", width=UI_WIDTH))
            raise typer.Exit()
        profile = selected_profile
    else:
        profile = profile.lower()
        console.print(Align.center(f"[yellow]Bypassing interactive menu using explicitly declared CLI flag: [bold]{PROFILE_DISPLAY_NAMES[profile]}[/bold][/yellow]\n", width=UI_WIDTH))

    # --- CURVE CO-DOMAIN INTERPOLATION MATCHING MATRIX ---
    target = TARGET_PROFILES[profile]
    target_freqs, target_gains = zip(*target)
    interp_target = np.interp(fft_freqs, target_freqs, target_gains)
    
    raw_delta = interp_target - ltas
    clamped_delta = np.clip(raw_delta, CLAMP_MIN_GAIN, CLAMP_MAX_GAIN) 
    smoothed_delta = np.convolve(clamped_delta, np.ones(SMOOTHING_WINDOW)/SMOOTHING_WINDOW, mode='same')

    export_freqs = [20, 50, 100, 200, 400, 800, 1500, 3000, 5000, 8000, 12000, 16000, 20000]
    export_gains = [float(np.interp(f, fft_freqs, smoothed_delta)) for f in export_freqs]

    # --- FILE SERIALIZATION SYSTEM ---
    preset_title = f"Wizard_{profile.upper()}_{Path(chosen_file).stem}"
    xml_content = build_audacity_xml(export_freqs, export_gains)
    
    local_out_path = OUTPUT_DIR / f"{preset_title}.xml"
    local_out_path.write_text(xml_content, encoding="utf-8")
    
    audacity_folder = get_audacity_presets_path()
    injected_successfully = False
    if audacity_folder and audacity_folder.exists():
        audacity_out_path = audacity_folder / f"{preset_title}.txt"
        audacity_out_path.write_text(xml_content, encoding="utf-8")
        injected_successfully = True

    # ────────────────────────────────────────────────────────────────────────
    # --- RIGID TRACKING SYMMETRICAL STEREO METER GRAPH ENGINE ---
    # ────────────────────────────────────────────────────────────────────────
    # Standardized matching widths directly mapped to header bounds to prevent wrapping
    MAX_BLOCKS = 12
    header_visual = f"[bold red]{'Cuts (-9dB)':>12}[/bold red]│[bold cyan]{'(+6dB) Boosts':<12}[/bold cyan]"
    
    eq_table = Table(
        title="\n[bold]Generated Correction Curve Layout[/bold]", 
        title_justify="left",
        box=None, 
        width=UI_WIDTH - 4,
        padding=(0, 1)
    )
    eq_table.add_column("Frequency Node", justify="right", style="dim", width=16)
    eq_table.add_column(header_visual, justify="center", width=25)
    eq_table.add_column("Gain Delta", justify="left", width=12)

    for f, g in zip(export_freqs, export_gains):
        freq_label = f"{f} Hz" if f < 1000 else f"{f/1000:.1f} kHz"
        
        if g < 0:
            # Symmetrical scale leftward against absolute floor (-9.0 dB)
            num_blocks = min(int(round(abs(g) / abs(CLAMP_MIN_GAIN) * MAX_BLOCKS)), MAX_BLOCKS)
            # Extends left from the center column line
            left_side = f"[dim]{'░' * (MAX_BLOCKS - num_blocks)}[/dim][bold red]{'█' * num_blocks}[/bold red]"
            right_side = f"[dim]{'░' * MAX_BLOCKS}[/dim]"
            gain_label = f"[bold red]{g:+.1f} dB[/bold red]"
        elif g > 0:
            # Symmetrical scale rightward against absolute ceiling (+6.0 dB)
            num_blocks = min(int(round(g / CLAMP_MAX_GAIN * MAX_BLOCKS)), MAX_BLOCKS)
            # Extends right from the center column line
            left_side = f"[dim]{'░' * MAX_BLOCKS}[/dim]"
            right_side = f"[bold cyan]{'█' * num_blocks}[/bold cyan][dim]{'░' * (MAX_BLOCKS - num_blocks)}[/dim]"
            gain_label = f"[bold green]{g:+.1f} dB[/bold green]"
        else:
            left_side = f"[dim]{'░' * MAX_BLOCKS}[/dim]"
            right_side = f"[dim]{'░' * MAX_BLOCKS}[/dim]"
            gain_label = f"[dim]0.0 dB[/dim]"
            
        center_slider = f"{left_side}│{right_side}"
        eq_table.add_row(freq_label, center_slider, gain_label)

    # --- SYSTEM SUMMARY STATUS TERMINAL DASHBOARD ---
    dashboard_elements = []
    dashboard_elements.append("[bold green]Processing Complete! 🎉[/bold green]")
    dashboard_elements.append("────────────────────────────────────────────────────────────────────────")
    dashboard_elements.append(f"📥 [bold]Input File:[/bold]     {chosen_file} " + ("[dim](Stereo Downmixed)[/dim]" if is_stereo else "[dim](Native Mono)[/dim]"))
    dashboard_elements.append(f"💾 [bold]Target Preset:[/bold]  {PROFILE_DISPLAY_NAMES[profile]}")
    
    clipping_status = f"[bold red]High Risk ({clipping_pct:.2f}% detected)[/bold red]" if clipping_pct > 0.5 else f"Minimal ({clipping_pct:.2f}% detected)"
    dashboard_elements.append(f"🚨 [bold]Clipping Risk:[/bold]  {clipping_status}")
    
    dashboard_elements.append(eq_table)
    dashboard_elements.append("")
    
    dashboard_elements.append(f"[bold green]✓[/bold green] Local backup generated: [cyan]{local_out_path}[/cyan]")
    if injected_successfully:
        dashboard_elements.append(f"[bold green]✓[/bold green] Direct Inject Successful! Audacity preset folder updated.")
        dashboard_elements.append(f"\n🧙‍♂️ [bold magenta]Wizard Tip:[/bold magenta] Open Audacity, navigate to [yellow]Effects -> Filter Curve EQ[/yellow],")
        dashboard_elements.append(f"click [yellow]\"Manage\" -> \"Presets\"[/yellow], and your new [yellow]\"{preset_title}\"[/yellow] will be waiting for you!")
    else:
        dashboard_elements.append(f"⚠️ [yellow]Could not write direct preset to AppData folder. Please manually load the XML from the backup folder.[/yellow]")
    dashboard_elements.append("────────────────────────────────────────────────────────────────────────")

    console.print(Align.center(Group(*dashboard_elements), width=UI_WIDTH))

if __name__ == "__main__":
    app()